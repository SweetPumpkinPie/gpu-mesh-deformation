extends Node3D

@export_group("Grid Settings")
@export_range(16, 1024, 16) var sphere_rings: int = 128
@export_range(16, 1024, 16) var sphere_radial_segments: int = 256
@export var sphere_radius: float = 1.0
@export var custom_mesh: Mesh ## If you specify a .glb mesh here, it will be used instead of the sphere

@export_group("Brush Settings")
@export var brush_radius: float = 0.35

@onready var mesh_instance: MeshInstance3D = $DeformableMesh
@onready var brush_cursor: MeshInstance3D = $BrushCursor
@onready var camera: Camera3D = $CameraPivot/Camera3D

# Links to the low-level rendering API (Vulkan)
var rd: RenderingDevice
var vertex_buffer_rid: RID
var rest_vertex_buffer_rid: RID
var normal_buffer_rid: RID
var index_buffer_rid: RID

# Geometry data on the CPU side
var cpu_vertices: PackedVector3Array
var cpu_rest_vertices: PackedVector3Array
var cpu_normals: PackedVector3Array
var cpu_indices: PackedInt32Array
var vertex_count: int = 0
var triangle_count: int = 0

# Cursor/beam status
var is_hovering_mesh: bool = false
var brush_world_pos: Vector3 = Vector3.ZERO

func _ready() -> void:
	_setup_brush_cursor()
	_generate_and_extract_mesh()
	_init_gpu_buffers()

func _process(_delta: float) -> void:
	_update_raycast()
	
	# Display basic telemetry in the window header
	var fps := Engine.get_frames_per_second()
	var frame_time := 1000.0 / maxf(fps, 1.0)
	DisplayServer.window_set_title(
		"GPU Mesh Deformer | Vertices: %d | Triangles: %d | FPS: %d (%.2f ms)" % [
			vertex_count, triangle_count, fps, frame_time
		]
	)

## 1. Configuring a semi-transparent sphere to visualize the brush radius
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

## 2. Generating a High-Polygon Model and Extracting Arrays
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
	
	var surface_arrays := source_mesh.surface_get_arrays(0)
	cpu_vertices = surface_arrays[Mesh.ARRAY_VERTEX]
	cpu_rest_vertices = cpu_vertices.duplicate()
	cpu_normals = surface_arrays[Mesh.ARRAY_NORMAL]
	cpu_indices = surface_arrays[Mesh.ARRAY_INDEX]
	
	vertex_count = cpu_vertices.size()
	triangle_count = cpu_indices.size() / 3
	
	# Create a working ArrayMesh that we'll be managing
	var array_mesh := ArrayMesh.new()
	array_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, surface_arrays)
	mesh_instance.mesh = array_mesh
	
	# A pleasant matte material that allows for the observation of light and shadow during deformation
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.85, 0.82, 0.78)
	mat.roughness = 0.45
	mat.metallic = 0.05
	mesh_instance.material_override = mat
	
	print("--- Geometry initialized ---")
	print("Number of vertices: ", vertex_count)
	print("Number of triangles: ", triangle_count)

## 3. Packing data into std430 (16 bytes per vector) and sending it to SSBO
func _init_gpu_buffers() -> void:
	# Create a Local RenderingDevice
	rd = RenderingServer.create_local_rendering_device()
	if rd == null:
		push_error("Failed to initialize RenderingDevice! Check the Forward+ mode.")
		return
	
	var packed_vertices := _pack_vec3_to_std430(cpu_vertices, 1.0)
	var packed_normals := _pack_vec3_to_std430(cpu_normals, 0.0)
	var index_bytes := cpu_indices.to_byte_array()
	
	# Creating SSBO buffers in video memory
	vertex_buffer_rid = rd.storage_buffer_create(packed_vertices.size(), packed_vertices)
	rest_vertex_buffer_rid = rd.storage_buffer_create(packed_vertices.size(), packed_vertices)
	normal_buffer_rid = rd.storage_buffer_create(packed_normals.size(), packed_normals)
	index_buffer_rid = rd.storage_buffer_create(index_bytes.size(), index_bytes)
	
	var total_vram_mb := float(packed_vertices.size() * 2 + packed_normals.size() + index_bytes.size()) / (1024.0 * 1024.0)
	print("SSBO buffers have been successfully created in VRAM. Used: %.2f MB" % total_vram_mb)

## Converting a PackedVector3Array to a float array with a step size of 4 (x, y, z, w) for std430 alignment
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

## 4. Ray tracing from the mouse cursor to the model's surface
func _update_raycast() -> void:
	var mouse_pos := get_viewport().get_mouse_position()
	var ray_origin := camera.project_ray_origin(mouse_pos)
	var ray_dir := camera.project_ray_normal(mouse_pos)
	
	# For fast ray tracing without the heavy computational load of recalculating Physics Colliders every frame,
	# we compute the analytical intersection of the ray with a sphere (or a local AABB)
	var hit_point = _intersect_ray_sphere(ray_origin, ray_dir, mesh_instance.global_position, sphere_radius)
	if hit_point != null:
		is_hovering_mesh = true
		brush_world_pos = hit_point
		brush_cursor.visible = true
		brush_cursor.global_position = brush_world_pos
		brush_cursor.scale = Vector3.ONE * brush_radius
	else:
		is_hovering_mesh = false
		brush_cursor.visible = false

## Analytical intersection of a ray and a sphere (returns the nearest entry point or null)
func _intersect_ray_sphere(ray_origin: Vector3, ray_dir: Vector3, sphere_center: Vector3, radius: float) -> Variant:
	var oc := ray_origin - sphere_center
	var b := oc.dot(ray_dir)
	var c := oc.dot(oc) - radius * radius
	var discriminant := b * b - c
	if discriminant < 0.0:
		return null
	var t := -b - sqrt(discriminant)
	if t < 0.0:
		return null
	return ray_origin + ray_dir * t

func _exit_tree() -> void:
	# An Important Best Practice in Godot 4: Manually Freeing the RID in the RenderingDevice to Prevent VRAM Leaks
	if rd != null:
		if vertex_buffer_rid.is_valid(): rd.free_rid(vertex_buffer_rid)
		if rest_vertex_buffer_rid.is_valid(): rd.free_rid(rest_vertex_buffer_rid)
		if normal_buffer_rid.is_valid(): rd.free_rid(normal_buffer_rid)
		if index_buffer_rid.is_valid(): rd.free_rid(index_buffer_rid)
		rd.free()
