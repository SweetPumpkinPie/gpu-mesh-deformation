#[compute]
#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

// Binding 0: Current deformable vertex positions (std430 vec4)
layout(set = 0, binding = 0, std430) restrict buffer PositionBuffer {
	vec4 positions[];
};

// Binding 1: Original rest vertex positions
layout(set = 0, binding = 1, std430) restrict readonly buffer RestPositionBuffer {
	vec4 rest_positions[];
};

// Binding 2: Vertex normals (std430 vec4)
layout(set = 0, binding = 2, std430) restrict buffer NormalBuffer {
	vec4 normals[];
};

// Binding 3: Triangle indices (3 uints per triangle)
layout(set = 0, binding = 3, std430) restrict readonly buffer IndexBuffer {
	uint indices[];
};

// Binding 4: Fixed-point atomic normal accumulator (3 ints per vertex: nx, ny, nz)
layout(set = 0, binding = 4, std430) restrict buffer AtomicNormalBuffer {
	int atomic_normals[];
};

// Binding 5: Output RGBA32F texture shared with the rendering Vertex Shader
layout(rgba32f, set = 0, binding = 5) restrict writeonly uniform image2D out_data_tex;

// Push Constants (64 bytes total)
layout(push_constant, std430) uniform Params {
	vec4 brush_pos_radius;   // xyz = local brush pos, w = radius
	vec4 brush_dir_strength; // xyz = brush dir, w = signed strength
	uint vertex_count;
	uint triangle_count;
	float delta_time;
	float elasticity;
	float noise_amount;
	uint pass_mode;          // 0 = Deform Vertices, 1 = Accumulate Face Normals, 2 = Normalize & Write Texture
	uint tex_width;
	uint norm_row_offset;
} params;

const float FIXED_POINT_SCALE = 1048576.0; // 2^20 scale for high-precision integer atomicAdd

float hash31(vec3 p) {
	p = fract(p * 0.1031);
	p += dot(p, p.zyx + 31.32);
	return fract((p.x + p.y) * p.z);
}

void pass_deform_vertices(uint id) {
	if (id >= params.vertex_count) {
		return;
	}

	vec3 pos = positions[id].xyz;
	vec3 rest_pos = rest_positions[id].xyz;
	vec3 norm = normalize(normals[id].xyz);

	float brush_radius = params.brush_pos_radius.w;
	float brush_strength = params.brush_dir_strength.w;

	if (abs(brush_strength) > 0.0001) {
		vec3 brush_center = params.brush_pos_radius.xyz;
		float dist = distance(pos, brush_center);

		if (dist < brush_radius) {
			float falloff = 1.0 - smoothstep(0.0, brush_radius, dist);
			float n = (hash31(pos * 12.0) * 2.0 - 1.0) * params.noise_amount;
			float displacement = falloff * brush_strength * (1.0 + n) * params.delta_time;
			pos += norm * displacement;
		}
	}

	if (params.elasticity > 0.0001) {
		float return_factor = clamp(params.elasticity * params.delta_time, 0.0, 1.0);
		pos = mix(pos, rest_pos, return_factor);
	}

	positions[id].xyz = pos;

	// Clear fixed-point normal accumulator before Pass 1
	uint base_atomic = id * 3u;
	atomic_normals[base_atomic + 0u] = 0;
	atomic_normals[base_atomic + 1u] = 0;
	atomic_normals[base_atomic + 2u] = 0;
}

void pass_accumulate_face_normals(uint tri_id) {
	if (tri_id >= params.triangle_count) {
		return;
	}

	uint i0 = indices[tri_id * 3u + 0u];
	uint i1 = indices[tri_id * 3u + 1u];
	uint i2 = indices[tri_id * 3u + 2u];

	vec3 v0 = positions[i0].xyz;
	vec3 v1 = positions[i1].xyz;
	vec3 v2 = positions[i2].xyz;

	// Cross product of triangle edges yields area-weighted face normal
	// (Note: Godot winding order for front-facing triangles uses cross(v2 - v0, v1 - v0))
	vec3 face_normal = cross(v2 - v0, v1 - v0);
	float len = length(face_normal);
	if (len > 1e-8) {
		face_normal /= len;
	}

	ivec3 scaled_n = ivec3(clamp(face_normal, -1.0, 1.0) * FIXED_POINT_SCALE);

	// Atomically accumulate face normal into all 3 vertices of the triangle
	atomicAdd(atomic_normals[i0 * 3u + 0u], scaled_n.x);
	atomicAdd(atomic_normals[i0 * 3u + 1u], scaled_n.y);
	atomicAdd(atomic_normals[i0 * 3u + 2u], scaled_n.z);

	atomicAdd(atomic_normals[i1 * 3u + 0u], scaled_n.x);
	atomicAdd(atomic_normals[i1 * 3u + 1u], scaled_n.y);
	atomicAdd(atomic_normals[i1 * 3u + 2u], scaled_n.z);

	atomicAdd(atomic_normals[i2 * 3u + 0u], scaled_n.x);
	atomicAdd(atomic_normals[i2 * 3u + 1u], scaled_n.y);
	atomicAdd(atomic_normals[i2 * 3u + 2u], scaled_n.z);
}

void pass_finalize_normals_and_write_tex(uint id) {
	if (id >= params.vertex_count) {
		return;
	}

	uint base_atomic = id * 3u;
	vec3 accum_n = vec3(
		float(atomic_normals[base_atomic + 0u]),
		float(atomic_normals[base_atomic + 1u]),
		float(atomic_normals[base_atomic + 2u])
	);

	vec3 final_norm = length(accum_n) > 1e-5 ? normalize(accum_n) : normalize(normals[id].xyz);
	normals[id].xyz = final_norm;

	vec3 pos = positions[id].xyz;

	// Write directly to 2D texture layout for zero-unpack Vertex Shader consumption
	int col = int(id % params.tex_width);
	int row = int(id / params.tex_width);

	imageStore(out_data_tex, ivec2(col, row), vec4(pos, 1.0));
	imageStore(out_data_tex, ivec2(col, row + int(params.norm_row_offset)), vec4(final_norm, 0.0));
}

void main() {
	uint id = gl_GlobalInvocationID.x;

	if (params.pass_mode == 0u) {
		pass_deform_vertices(id);
	} else if (params.pass_mode == 1u) {
		pass_accumulate_face_normals(id);
	} else {
		pass_finalize_normals_and_write_tex(id);
	}
}