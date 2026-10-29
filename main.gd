extends Node3D

@export_group("Mesh Settings")
@export_range(16, 1024, 16) var sphere_rings: int = 128
@export_range(16, 1024, 16) var sphere_radial_segments: int = 256
@export var sphere_radius: float = 1.0
@export var custom_mesh: Mesh

@export_group("Deformation Settings")
@export var use_gpu: bool = true
@export var brush_radius: float = 0.35
@export var brush_strength: float = 1.8
@export var elasticity: float = 0.0 ## 0.0 = plastic deformation, >0.0 = elastic spring return
@export var noise_amount: float = 0.25

@onready var mesh_instance: MeshInstance3D = $DeformableMesh
@onready var brush_cursor: MeshInstance3D = $BrushCursor
@onready var camera: Camera3D = $CameraPivot/Camera3D

# Low-level RenderingDevice & Compute Pipeline resources
var rd: RenderingDevice
var shader_rid: RID
var pipeline_rid: RID
var uniform_set_rid: RID

var vertex_buffer_rid: RID
var rest_vertex_buffer_rid: RID
var normal_buffer_rid: RID
var index_buffer_rid: RID

# Geometry arrays on CPU
var surface_arrays: Array
var cpu_vertices: PackedVector3Array
var cpu_rest_vertices: PackedVector3Array
var cpu_normals: PackedVector3Array
var cpu_indices: PackedInt32Array
var vertex_count: int = 0
var triangle_count: int = 0

# Interaction state
var is_hovering_mesh: bool = false
var brush_world_pos: Vector3 = Vector3.ZERO
var last_deform_time_ms: float = 0.0
var hud_label: Label

func _ready() -> void:
	_setup_hud()
	_setup_brush_cursor()
	_generate_and_extract_mesh()
	_init_gpu_pipeline()

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_TAB:
				use_gpu = not use_gpu
				if use_gpu:
					_sync_cpu_to_gpu()
			KEY_R:
				elasticity = 1.5 if elasticity == 0.0 else 0.0
			KEY_C:
				_reset_mesh()

func _process(delta: float) -> void:
	_update_raycast()

	var is_lmb_pressed := Input.is_mouse_button_pressed(MOUSE_BUTTON_LEFT)
	var is_shift_pressed := Input.is_key_pressed(KEY_SHIFT)

	var active_strength := 0.0
	if is_hovering_mesh and is_lmb_pressed:
		active_strength = -brush_strength if is_shift_pressed else brush_strength

	# Run deformation pass only when actively sculpting or when elastic return is active
	if absf(active_strength) > 0.0001 or elasticity > 0.0001:
		var start_usec := Time.get_ticks_usec()
		if use_gpu:
			_deform_gpu(delta, active_strength)
		else:
			_deform_cpu(delta, active_strength)
		last_deform_time_ms = float(Time.get_ticks_usec() - start_usec) / 1000.0
	else:
		last_deform_time_ms = 0.0

	_update_hud()

## Creates an on-screen telemetry HUD (works inside embedded Game tab on macOS)
func _setup_hud() -> void:
	var canvas := CanvasLayer.new()
	add_child(canvas)

	var panel := PanelContainer.new()
	panel.position = Vector2(16, 16)
	canvas.add_child(panel)

	hud_label = Label.new()
	hud_label.add_theme_font_size_override("font_size", 14)
	panel.add_child(hud_label)

func _update_hud() -> void:
	var fps := Engine.get_frames_per_second()
	var frame_time := 1000.0 / maxf(fps, 1.0)
	var mode_str := "GPU (Compute Shader)" if use_gpu else "CPU (GDScript Loop)"
	var elastic_str := "ON (%.1f)" % elasticity if elasticity > 0.0 else "OFF (Plastic)"

	hud_label.text = (
		"Mode: %s [Press TAB to switch]\n" % mode_str +
		"Vertices: %d | Triangles: %d\n" % [vertex_count, triangle_count] +
		"FPS: %d (Frame: %.2f ms)\n" % [fps, frame_time] +
		"Deform Pass Time: %.2f ms\n" % last_deform_time_ms +
		"Elastic Return: %s [Press R to toggle]\n" % elastic_str +
		"Controls: LMB = Pull | Shift+LMB = Push | RMB = Orbit | C = Reset"
	)

func _setup_brush_cursor() -> void:
	var cursor_sphere := SphereMesh.new()
	cursor_sphere.radius = 1.0
	cursor_sphere.height = 2.0
	cursor_sphere.radial_segments = 32
	cursor_sphere.rings = 16
	brush_cursor.mesh = cursor_sphere

	var mat := StandardMaterial3D.new()
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.albedo_color = Color(0.1, 0.8, 1.0, 0.35)
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	brush_cursor.material_override = mat
	brush_cursor.scale = Vector3.ONE * brush_radius

func _generate_and_extract_mesh() -> void:
	var source_mesh: Mesh
	if custom_mesh != null:
		source_mesh = custom_mesh
	else:
		var sphere := SphereMesh.new()
		sphere.radius = sphere_radius
		sphere.height = sphere_radius * 2.0
		sphere.rings = sphere_rings
		sphere.radial_segments = sphere_radial_segments
		source_mesh = sphere

	surface_arrays = source_mesh.surface_get_arrays(0)
	cpu_vertices = surface_arrays[Mesh.ARRAY_VERTEX].duplicate()
	cpu_rest_vertices = cpu_vertices.duplicate()
	cpu_normals = surface_arrays[Mesh.ARRAY_NORMAL].duplicate()
	cpu_indices = surface_arrays[Mesh.ARRAY_INDEX]

	vertex_count = cpu_vertices.size()
	triangle_count = cpu_indices.size() / 3

	var array_mesh := ArrayMesh.new()
	array_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, surface_arrays)
	mesh_instance.mesh = array_mesh

	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.85, 0.82, 0.78)
	mat.roughness = 0.45
	mat.metallic = 0.05
	mesh_instance.material_override = mat

	print("--- Geometry initialized ---")
	print("Number of vertices: ", vertex_count)
	print("Number of triangles: ", triangle_count)

func _init_gpu_pipeline() -> void:
	rd = RenderingServer.create_local_rendering_device()
	if rd == null:
		push_error("Failed to create local RenderingDevice.")
		return

	# 1. Allocate SSBO buffers aligned to std430 (vec4 = 16 bytes per element)
	var packed_vertices := _pack_vec3_to_std430(cpu_vertices, 1.0)
	var packed_normals := _pack_vec3_to_std430(cpu_normals, 0.0)
	var index_bytes := cpu_indices.to_byte_array()

	vertex_buffer_rid = rd.storage_buffer_create(packed_vertices.size(), packed_vertices)
	rest_vertex_buffer_rid = rd.storage_buffer_create(packed_vertices.size(), packed_vertices)
	normal_buffer_rid = rd.storage_buffer_create(packed_normals.size(), packed_normals)
	index_buffer_rid = rd.storage_buffer_create(index_bytes.size(), index_bytes)

	var total_vram_mb := float(packed_vertices.size() * 2 + packed_normals.size() + index_bytes.size()) / (1024.0 * 1024.0)
	print("SSBO buffers have been successfully created in VRAM. Used: %.2f MB" % total_vram_mb)

	# 2. Load and compile GLSL Compute Shader
	var shader_file: RDShaderFile = load("res://deform_compute.glsl")
	if shader_file == null:
		push_error("Could not load res://deform_compute.glsl! Make sure the file exists.")
		return

	var shader_spirv: RDShaderSPIRV = shader_file.get_spirv()
	if shader_spirv.compile_error_compute != "":
		push_error("Compute Shader compile error:\n" + shader_spirv.compile_error_compute)
		return

	shader_rid = rd.shader_create_from_spirv(shader_spirv)
	pipeline_rid = rd.compute_pipeline_create(shader_rid)

	# 3. Bind SSBOs to Uniform Set 0
	var u_pos := RDUniform.new()
	u_pos.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u_pos.binding = 0
	u_pos.add_id(vertex_buffer_rid)

	var u_rest := RDUniform.new()
	u_rest.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u_rest.binding = 1
	u_rest.add_id(rest_vertex_buffer_rid)

	var u_norm := RDUniform.new()
	u_norm.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u_norm.binding = 2
	u_norm.add_id(normal_buffer_rid)

	uniform_set_rid = rd.uniform_set_create([u_pos, u_rest, u_norm], shader_rid, 0)
	print("Compute Pipeline initialized successfully.")

## GPU Compute Shader execution pass
func _deform_gpu(delta: float, active_strength: float) -> void:
	var local_brush_pos := mesh_instance.to_local(brush_world_pos)
	var brush_dir := local_brush_pos.normalized()

	# Build 48-byte Push Constant byte buffer matching GLSL layout
	var push_constant := PackedByteArray()
	push_constant.resize(48)
	# vec4 brush_pos_radius
	push_constant.encode_float(0, local_brush_pos.x)
	push_constant.encode_float(4, local_brush_pos.y)
	push_constant.encode_float(8, local_brush_pos.z)
	push_constant.encode_float(12, brush_radius)
	# vec4 brush_dir_strength
	push_constant.encode_float(16, brush_dir.x)
	push_constant.encode_float(20, brush_dir.y)
	push_constant.encode_float(24, brush_dir.z)
	push_constant.encode_float(28, active_strength)
	# Scalars (vertex_count, delta_time, elasticity, noise_amount)
	push_constant.encode_u32(32, vertex_count)
	push_constant.encode_float(36, delta)
	push_constant.encode_float(40, elasticity)
	push_constant.encode_float(44, noise_amount)

	var workgroups_x := ceili(float(vertex_count) / 64.0)

	var compute_list := rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(compute_list, pipeline_rid)
	rd.compute_list_bind_uniform_set(compute_list, uniform_set_rid, 0)
	rd.compute_list_set_push_constant(compute_list, push_constant, push_constant.size())
	rd.compute_list_dispatch(compute_list, workgroups_x, 1, 1)
	rd.compute_list_end()

	rd.submit()
	rd.sync()

	# Read back modified buffers from GPU to update ArrayMesh
	# (In Stage 3 we will also explore direct RenderingServer buffer updates)
	var out_pos_bytes := rd.buffer_get_data(vertex_buffer_rid)
	var out_norm_bytes := rd.buffer_get_data(normal_buffer_rid)

	_unpack_std430_to_vec3(out_pos_bytes, cpu_vertices)
	_unpack_std430_to_vec3(out_norm_bytes, cpu_normals)
	_apply_arrays_to_mesh()

## Equivalent single-threaded CPU deformation pass for Chapter 3 benchmarking
func _deform_cpu(delta: float, active_strength: float) -> void:
	var local_brush_pos := mesh_instance.to_local(brush_world_pos)
	var has_brush := absf(active_strength) > 0.0001
	var has_elasticity := elasticity > 0.0001
	var return_factor := clampf(elasticity * delta, 0.0, 1.0)

	for i in range(vertex_count):
		var pos := cpu_vertices[i]
		var norm := cpu_normals[i]

		if has_brush:
			var dist := pos.distance_to(local_brush_pos)
			if dist < brush_radius:
				var falloff := 1.0 - smoothstep(0.0, brush_radius, dist)
				var n := (_hash31_cpu(pos * 12.0) * 2.0 - 1.0) * noise_amount
				var displacement := falloff * active_strength * (1.0 + n) * delta
				pos += norm * displacement

				var radial_dir := (pos - local_brush_pos).normalized()
				norm = norm.lerp(radial_dir * signf(active_strength), falloff * 0.25).normalized()

		if has_elasticity:
			var rest_pos := cpu_rest_vertices[i]
			pos = pos.lerp(rest_pos, return_factor)
			norm = norm.lerp(rest_pos.normalized(), return_factor).normalized()

		cpu_vertices[i] = pos
		cpu_normals[i] = norm

	_apply_arrays_to_mesh()

func _hash31_cpu(p: Vector3) -> float:
	var px := fposmod(p.x * 0.1031, 1.0)
	var py := fposmod(p.y * 0.1031, 1.0)
	var pz := fposmod(p.z * 0.1031, 1.0)
	var d := px * (pz + 31.32) + py * (py + 31.32) + pz * (px + 31.32)
	px += d
	py += d
	pz += d
	return fposmod((px + py) * pz, 1.0)

func _apply_arrays_to_mesh() -> void:
	surface_arrays[Mesh.ARRAY_VERTEX] = cpu_vertices
	surface_arrays[Mesh.ARRAY_NORMAL] = cpu_normals
	var array_mesh := mesh_instance.mesh as ArrayMesh
	array_mesh.clear_surfaces()
	array_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, surface_arrays)

func _sync_cpu_to_gpu() -> void:
	var packed_vertices := _pack_vec3_to_std430(cpu_vertices, 1.0)
	var packed_normals := _pack_vec3_to_std430(cpu_normals, 0.0)
	rd.buffer_update(vertex_buffer_rid, 0, packed_vertices.size(), packed_vertices)
	rd.buffer_update(normal_buffer_rid, 0, packed_normals.size(), packed_normals)

func _reset_mesh() -> void:
	cpu_vertices = cpu_rest_vertices.duplicate()
	for i in range(vertex_count):
		cpu_normals[i] = cpu_rest_vertices[i].normalized()
	_sync_cpu_to_gpu()
	_apply_arrays_to_mesh()

func _pack_vec3_to_std430(vec_array: PackedVector3Array, w_value: float) -> PackedByteArray:
	var float_array := PackedFloat32Array()
	float_array.resize(vec_array.size() * 4)
	for i in range(vec_array.size()):
		var v := vec_array[i]
		var base_idx := i * 4
		float_array[base_idx + 0] = v.x
		float_array[base_idx + 1] = v.y
		float_array[base_idx + 2] = v.z
		float_array[base_idx + 3] = w_value
	return float_array.to_byte_array()

func _unpack_std430_to_vec3(byte_array: PackedByteArray, out_vec_array: PackedVector3Array) -> void:
	var float_array := byte_array.to_float32_array()
	var count := out_vec_array.size()
	for i in range(count):
		var base_idx := i * 4
		out_vec_array[i] = Vector3(
			float_array[base_idx + 0],
			float_array[base_idx + 1],
			float_array[base_idx + 2]
		)

func _update_raycast() -> void:
	var mouse_pos := get_viewport().get_mouse_position()
	var ray_origin := camera.project_ray_origin(mouse_pos)
	var ray_dir := camera.project_ray_normal(mouse_pos)

	var hit_dist := _intersect_ray_sphere(ray_origin, ray_dir, mesh_instance.global_position, sphere_radius)
	if hit_dist >= 0.0:
		is_hovering_mesh = true
		brush_world_pos = ray_origin + ray_dir * hit_dist
		brush_cursor.visible = true
		brush_cursor.global_position = brush_world_pos
		brush_cursor.scale = Vector3.ONE * brush_radius
	else:
		is_hovering_mesh = false
		brush_cursor.visible = false

## Returns distance t along ray to sphere surface, or -1.0 if no intersection
func _intersect_ray_sphere(ray_origin: Vector3, ray_dir: Vector3, sphere_center: Vector3, radius: float) -> float:
	var oc := ray_origin - sphere_center
	var b := oc.dot(ray_dir)
	var c := oc.dot(oc) - radius * radius
	var discriminant := b * b - c
	if discriminant < 0.0:
		return -1.0
	var t := -b - sqrt(discriminant)
	return t if t >= 0.0 else -1.0

func _exit_tree() -> void:
	if rd != null:
		if uniform_set_rid.is_valid(): rd.free_rid(uniform_set_rid)
		if pipeline_rid.is_valid(): rd.free_rid(pipeline_rid)
		if shader_rid.is_valid(): rd.free_rid(shader_rid)
		if vertex_buffer_rid.is_valid(): rd.free_rid(vertex_buffer_rid)
		if rest_vertex_buffer_rid.is_valid(): rd.free_rid(rest_vertex_buffer_rid)
		if normal_buffer_rid.is_valid(): rd.free_rid(normal_buffer_rid)
		if index_buffer_rid.is_valid(): rd.free_rid(index_buffer_rid)
		rd.free()
