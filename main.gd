extends Node3D

enum ExecutionMode {
	GPU_ZERO_COPY,      ## Direct VRAM texture sharing (0 bytes copied to CPU)
	GPU_NAIVE_READBACK, ## Stage 2 bottleneck demo: GPU -> CPU unpack -> ArrayMesh rebuild
	CPU_GDSCRIPT        ## Single-threaded GDScript loop + ArrayMesh rebuild
}

@export_group("Mesh Settings")
@export_range(16, 1024, 16) var sphere_rings: int = 128
@export_range(16, 1024, 16) var sphere_radial_segments: int = 256
@export var sphere_radius: float = 1.0
@export var custom_mesh: Mesh

@export_group("Deformation Settings")
@export var exec_mode: ExecutionMode = ExecutionMode.GPU_ZERO_COPY
@export var brush_radius: float = 0.35
@export var brush_strength: float = 1.8
@export var elasticity: float = 0.0
@export var noise_amount: float = 0.25

@onready var mesh_instance: MeshInstance3D = $DeformableMesh
@onready var brush_cursor: MeshInstance3D = $BrushCursor
@onready var camera: Camera3D = $CameraPivot/Camera3D

const TEX_WIDTH: int = 1024

# Main RenderingDevice resources (Shared with Godot's Forward+ renderer)
var rd: RenderingDevice
var shader_rid: RID
var pipeline_rid: RID
var uniform_set_rid: RID

var vertex_buffer_rid: RID
var rest_vertex_buffer_rid: RID
var normal_buffer_rid: RID
var index_buffer_rid: RID
var atomic_normal_buffer_rid: RID
var data_tex_rid: RID

var gpu_texture_rd: Texture2DRD
var render_material: ShaderMaterial
var norm_row_offset: int = 64

# CPU Geometry arrays (used for initialization and CPU/Naive benchmark modes)
var surface_arrays: Array
var cpu_vertices: PackedVector3Array
var cpu_rest_vertices: PackedVector3Array
var cpu_normals: PackedVector3Array
var cpu_indices: PackedInt32Array
var vertex_count: int = 0
var triangle_count: int = 0

# Interaction & Telemetry state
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
				# Cycle through the 3 modes for Chapter 3 comparative analysis
				exec_mode = ((exec_mode + 1) % 3) as ExecutionMode
				_on_mode_changed()
			KEY_R:
				elasticity = 1.5 if elasticity == 0.0 else 0.0
			KEY_C:
				_reset_mesh()

func _on_mode_changed() -> void:
	if exec_mode == ExecutionMode.GPU_ZERO_COPY:
		_sync_cpu_to_gpu()
		render_material.set_shader_parameter("use_gpu_data", true)
		# Run one zero-strength pass to populate the VRAM texture
		_deform_gpu_zero_copy(0.016, 0.0)
	elif exec_mode == ExecutionMode.GPU_NAIVE_READBACK:
		_sync_cpu_to_gpu()
		render_material.set_shader_parameter("use_gpu_data", false)
	elif exec_mode == ExecutionMode.CPU_GDSCRIPT:
		# Fetch latest GPU state to CPU before starting CPU mode
		var out_pos_bytes := rd.buffer_get_data(vertex_buffer_rid)
		var out_norm_bytes := rd.buffer_get_data(normal_buffer_rid)
		_unpack_std430_to_vec3(out_pos_bytes, cpu_vertices)
		_unpack_std430_to_vec3(out_norm_bytes, cpu_normals)
		_apply_arrays_to_mesh()
		render_material.set_shader_parameter("use_gpu_data", false)

func _process(delta: float) -> void:
	_update_raycast()

	var is_lmb_pressed := Input.is_mouse_button_pressed(MOUSE_BUTTON_LEFT)
	var is_shift_pressed := Input.is_key_pressed(KEY_SHIFT)

	var active_strength := 0.0
	if is_hovering_mesh and is_lmb_pressed:
		active_strength = -brush_strength if is_shift_pressed else brush_strength

	if absf(active_strength) > 0.0001 or elasticity > 0.0001:
		var start_usec := Time.get_ticks_usec()
		match exec_mode:
			ExecutionMode.GPU_ZERO_COPY:
				_deform_gpu_zero_copy(delta, active_strength)
			ExecutionMode.GPU_NAIVE_READBACK:
				_deform_gpu_naive_readback(delta, active_strength)
			ExecutionMode.CPU_GDSCRIPT:
				_deform_cpu(delta, active_strength)
		last_deform_time_ms = float(Time.get_ticks_usec() - start_usec) / 1000.0
	else:
		last_deform_time_ms = 0.0

	_update_hud()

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
	var mode_names := [
		"1. GPU Zero-Copy (Shared VRAM Texture)",
		"2. GPU Naive Readback (PCIe/Unpack Bottleneck)",
		"3. CPU Single-Threaded (GDScript + ArrayMesh)"
	]
	var elastic_str := "ON (%.1f)" % elasticity if elasticity > 0.0 else "OFF (Plastic)"

	hud_label.text = (
		"Architecture Mode: %s [Press TAB to cycle]\n" % mode_names[exec_mode] +
		"Vertices: %d | Triangles: %d\n" % [vertex_count, triangle_count] +
		"FPS: %d (Total Frame: %.2f ms)\n" % [fps, frame_time] +
		"Deform Pass CPU Dispatch Time: %.3f ms\n" % last_deform_time_ms +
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

	# Encode vertex index (0..N-1) into UV2.x so the Vertex Shader can fetch from gpu_data_tex
	var uv2_array := PackedVector2Array()
	uv2_array.resize(vertex_count)
	for i in range(vertex_count):
		uv2_array[i] = Vector2(float(i), 0.0)
	surface_arrays[Mesh.ARRAY_TEX_UV2] = uv2_array

	var array_mesh := ArrayMesh.new()
	array_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, surface_arrays)
	mesh_instance.mesh = array_mesh

	# Calculate required height of our 2D data texture
	norm_row_offset = ceili(float(vertex_count) / float(TEX_WIDTH))

	render_material = ShaderMaterial.new()
	render_material.shader = load("res://deform_render.gdshader")
	render_material.set_shader_parameter("tex_width", TEX_WIDTH)
	render_material.set_shader_parameter("norm_row_offset", norm_row_offset)
	render_material.set_shader_parameter("use_gpu_data", true)
	mesh_instance.material_override = render_material

	print("--- Geometry initialized ---")
	print("Number of vertices: ", vertex_count)
	print("Number of triangles: ", triangle_count)

func _init_gpu_pipeline() -> void:
	# Use the MAIN RenderingDevice so Compute Shader and Vertex Shader share VRAM directly!
	rd = RenderingServer.get_rendering_device()
	if rd == null:
		push_error("Failed to retrieve main RenderingDevice.")
		return

	var packed_vertices := _pack_vec3_to_std430(cpu_vertices, 1.0)
	var packed_normals := _pack_vec3_to_std430(cpu_normals, 0.0)
	var index_bytes := cpu_indices.to_byte_array()

	var atomic_zero_bytes := PackedByteArray()
	atomic_zero_bytes.resize(vertex_count * 3 * 4) # 3 int32 per vertex

	vertex_buffer_rid = rd.storage_buffer_create(packed_vertices.size(), packed_vertices)
	rest_vertex_buffer_rid = rd.storage_buffer_create(packed_vertices.size(), packed_vertices)
	normal_buffer_rid = rd.storage_buffer_create(packed_normals.size(), packed_normals)
	index_buffer_rid = rd.storage_buffer_create(index_bytes.size(), index_bytes)
	atomic_normal_buffer_rid = rd.storage_buffer_create(atomic_zero_bytes.size(), atomic_zero_bytes)

	# Create shared RGBA32F 2D Texture in VRAM (Top half = Positions, Bottom half = Normals)
	var tex_format := RDTextureFormat.new()
	tex_format.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT
	tex_format.width = TEX_WIDTH
	tex_format.height = norm_row_offset * 2
	tex_format.usage_bits = (
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT |
		RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT |
		RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT
	)
	data_tex_rid = rd.texture_create(tex_format, RDTextureView.new())

	# Wrap low-level RID into a Godot Texture2DRD resource for the ShaderMaterial
	gpu_texture_rd = Texture2DRD.new()
	gpu_texture_rd.texture_rd_rid = data_tex_rid
	render_material.set_shader_parameter("gpu_data_tex", gpu_texture_rd)

	var total_vram_mb := float(
		packed_vertices.size() * 2 +
		packed_normals.size() +
		index_bytes.size() +
		atomic_zero_bytes.size() +
		(TEX_WIDTH * norm_row_offset * 2 * 16)
	) / (1024.0 * 1024.0)
	print("Shared VRAM buffers & textures allocated. Total VRAM used: %.2f MB" % total_vram_mb)

	# Compile Compute Shader
	var shader_file: RDShaderFile = load("res://deform_compute.glsl")
	var shader_spirv: RDShaderSPIRV = shader_file.get_spirv()
	if shader_spirv.compile_error_compute != "":
		push_error("Compute Shader compile error:\n" + shader_spirv.compile_error_compute)
		return

	shader_rid = rd.shader_create_from_spirv(shader_spirv)
	pipeline_rid = rd.compute_pipeline_create(shader_rid)

	# Bind all 6 resources to Uniform Set 0
	var u0 := _make_storage_uniform(0, vertex_buffer_rid)
	var u1 := _make_storage_uniform(1, rest_vertex_buffer_rid)
	var u2 := _make_storage_uniform(2, normal_buffer_rid)
	var u3 := _make_storage_uniform(3, index_buffer_rid)
	var u4 := _make_storage_uniform(4, atomic_normal_buffer_rid)

	var u5 := RDUniform.new()
	u5.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u5.binding = 5
	u5.add_id(data_tex_rid)

	uniform_set_rid = rd.uniform_set_create([u0, u1, u2, u3, u4, u5], shader_rid, 0)

	# Run initial compute pass to populate the shared VRAM texture before frame 1
	_deform_gpu_zero_copy(0.016, 0.0)
	print("Zero-Copy Compute Pipeline & Parallel Normal Recalculation initialized.")

func _make_storage_uniform(binding_idx: int, buffer_rid: RID) -> RDUniform:
	var u := RDUniform.new()
	u.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u.binding = binding_idx
	u.add_id(buffer_rid)
	return u

## Builds the 64-byte Push Constant array for a specific compute pass (0, 1, or 2)
func _build_push_constant(local_pos: Vector3, local_dir: Vector3, delta: float, active_strength: float, pass_mode: int) -> PackedByteArray:
	var pc := PackedByteArray()
	pc.resize(64)
	pc.encode_float(0, local_pos.x)
	pc.encode_float(4, local_pos.y)
	pc.encode_float(8, local_pos.z)
	pc.encode_float(12, brush_radius)

	pc.encode_float(16, local_dir.x)
	pc.encode_float(20, local_dir.y)
	pc.encode_float(24, local_dir.z)
	pc.encode_float(28, active_strength)

	pc.encode_u32(32, vertex_count)
	pc.encode_u32(36, triangle_count)
	pc.encode_float(40, delta)
	pc.encode_float(44, elasticity)
	pc.encode_float(48, noise_amount)
	pc.encode_u32(52, pass_mode)
	pc.encode_u32(56, TEX_WIDTH)
	pc.encode_u32(60, norm_row_offset)
	return pc

## Dispatches the 3-stage GPU compute pipeline (Deform -> Accumulate Face Normals -> Normalize & Store)
func _dispatch_gpu_passes(delta: float, active_strength: float) -> void:
	var local_brush_pos := mesh_instance.to_local(brush_world_pos)
	var brush_dir := local_brush_pos.normalized()

	var vertex_groups := ceili(float(vertex_count) / 64.0)
	var triangle_groups := ceili(float(triangle_count) / 64.0)

	var pc_pass0 := _build_push_constant(local_brush_pos, brush_dir, delta, active_strength, 0)
	var pc_pass1 := _build_push_constant(local_brush_pos, brush_dir, delta, active_strength, 1)
	var pc_pass2 := _build_push_constant(local_brush_pos, brush_dir, delta, active_strength, 2)

	var compute_list := rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(compute_list, pipeline_rid)
	rd.compute_list_bind_uniform_set(compute_list, uniform_set_rid, 0)

	# Pass 0: Vertex Deformation & Clear Atomic Normal Buffer
	rd.compute_list_set_push_constant(compute_list, pc_pass0, pc_pass0.size())
	rd.compute_list_dispatch(compute_list, vertex_groups, 1, 1)
	rd.compute_list_add_barrier(compute_list)

	# Pass 1: Parallel Triangle Face Normal Accumulation (atomicAdd)
	rd.compute_list_set_push_constant(compute_list, pc_pass1, pc_pass1.size())
	rd.compute_list_dispatch(compute_list, triangle_groups, 1, 1)
	rd.compute_list_add_barrier(compute_list)

	# Pass 2: Normalize Vertex Normals & Write to Shared VRAM Texture
	rd.compute_list_set_push_constant(compute_list, pc_pass2, pc_pass2.size())
	rd.compute_list_dispatch(compute_list, vertex_groups, 1, 1)

	rd.compute_list_end()

## Mode 1: True Zero-Copy GPU Pipeline (No CPU buffer readback, no GDScript loops!)
func _deform_gpu_zero_copy(delta: float, active_strength: float) -> void:
	_dispatch_gpu_passes(delta, active_strength)

## Mode 2: Naive GPU Readback (Demonstrates Chapter 1.2 bus & unpacking bottleneck)
func _deform_gpu_naive_readback(delta: float, active_strength: float) -> void:
	_dispatch_gpu_passes(delta, active_strength)
	var out_pos_bytes := rd.buffer_get_data(vertex_buffer_rid)
	var out_norm_bytes := rd.buffer_get_data(normal_buffer_rid)
	_unpack_std430_to_vec3(out_pos_bytes, cpu_vertices)
	_unpack_std430_to_vec3(out_norm_bytes, cpu_normals)
	_apply_arrays_to_mesh()

## Mode 3: Single-threaded CPU GDScript Loop + CPU Face Normal Recalculation
func _deform_cpu(delta: float, active_strength: float) -> void:
	var local_brush_pos := mesh_instance.to_local(brush_world_pos)
	var has_brush := absf(active_strength) > 0.0001
	var has_elasticity := elasticity > 0.0001
	var return_factor := clampf(elasticity * delta, 0.0, 1.0)

	# 1. Deform vertices on CPU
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

		if has_elasticity:
			pos = pos.lerp(cpu_rest_vertices[i], return_factor)

		cpu_vertices[i] = pos
		cpu_normals[i] = Vector3.ZERO

	# 2. Recalculate exact triangle normals on CPU (66,048 triangles)
	for t in range(triangle_count):
		var i0 := cpu_indices[t * 3 + 0]
		var i1 := cpu_indices[t * 3 + 1]
		var i2 := cpu_indices[t * 3 + 2]
		var v0 := cpu_vertices[i0]
		var v1 := cpu_vertices[i1]
		var v2 := cpu_vertices[i2]
		var fn := (v2 - v0).cross(v1 - v0).normalized()
		cpu_normals[i0] += fn
		cpu_normals[i1] += fn
		cpu_normals[i2] += fn

	for i in range(vertex_count):
		cpu_normals[i] = cpu_normals[i].normalized()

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
	if exec_mode == ExecutionMode.GPU_ZERO_COPY:
		_deform_gpu_zero_copy(0.016, 0.0)
	else:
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
	if gpu_texture_rd != null:
		gpu_texture_rd.texture_rd_rid = RID()
	if rd != null:
		if uniform_set_rid.is_valid(): rd.free_rid(uniform_set_rid)
		if pipeline_rid.is_valid(): rd.free_rid(pipeline_rid)
		if shader_rid.is_valid(): rd.free_rid(shader_rid)
		if data_tex_rid.is_valid(): rd.free_rid(data_tex_rid)
		if atomic_normal_buffer_rid.is_valid(): rd.free_rid(atomic_normal_buffer_rid)
		if vertex_buffer_rid.is_valid(): rd.free_rid(vertex_buffer_rid)
		if rest_vertex_buffer_rid.is_valid(): rd.free_rid(rest_vertex_buffer_rid)
		if normal_buffer_rid.is_valid(): rd.free_rid(normal_buffer_rid)
		if index_buffer_rid.is_valid(): rd.free_rid(index_buffer_rid)
