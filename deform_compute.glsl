#[compute]
#version 450

// Workgroup size: 64 threads per invocation group (optimal for Apple Silicon & modern GPUs)
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

// Binding 0: Current deformable vertex positions (xyz = position, w = weight/mask)
layout(set = 0, binding = 0, std430) restrict buffer PositionBuffer {
	vec4 positions[];
};

// Binding 1: Original rest vertex positions for elastic restoration
layout(set = 0, binding = 1, std430) restrict readonly buffer RestPositionBuffer {
	vec4 rest_positions[];
};

// Binding 2: Vertex normals (xyz = normal, w = unused)
layout(set = 0, binding = 2, std430) restrict buffer NormalBuffer {
	vec4 normals[];
};

// Push Constants (128 bytes max guaranteed by Vulkan/Metal spec, we use 48 bytes)
layout(push_constant, std430) uniform Params {
	vec4 brush_pos_radius;   // xyz = brush world position, w = brush radius
	vec4 brush_dir_strength; // xyz = brush direction/normal, w = signed brush strength
	uint vertex_count;       // Total number of vertices in mesh
	float delta_time;        // Frame delta time in seconds
	float elasticity;        // Elastic return speed (0.0 = plastic, >0.0 = elastic)
	float noise_amount;      // Procedural surface noise intensity
} params;

// Fast 3D hash function for procedural displacement noise
float hash31(vec3 p) {
	p = fract(p * 0.1031);
	p += dot(p, p.zyx + 31.32);
	return fract((p.x + p.y) * p.z);
}

void main() {
	uint id = gl_GlobalInvocationID.x;
	if (id >= params.vertex_count) {
		return;
	}

	vec3 pos = positions[id].xyz;
	vec3 rest_pos = rest_positions[id].xyz;
	vec3 norm = normalize(normals[id].xyz);

	// 1. Local Brush Modification (Falloff + Procedural Noise)
	float brush_radius = params.brush_pos_radius.w;
	float brush_strength = params.brush_dir_strength.w;

	if (abs(brush_strength) > 0.0001) {
		vec3 brush_center = params.brush_pos_radius.xyz;
		float dist = distance(pos, brush_center);

		if (dist < brush_radius) {
			// Smooth Hermite interpolation: 1.0 at center, 0.0 at brush boundary
			float falloff = 1.0 - smoothstep(0.0, brush_radius, dist);

			// Procedural noise modulated by vertex position
			float n = (hash31(pos * 12.0) * 2.0 - 1.0) * params.noise_amount;
			float displacement = falloff * brush_strength * (1.0 + n) * params.delta_time;

			pos += norm * displacement;

			// Approximate radial normal tilt before Stage 3 exact face-normal pass
			vec3 radial_dir = normalize(pos - brush_center + vec3(1e-6));
			norm = normalize(mix(norm, radial_dir * sign(brush_strength), falloff * 0.25));
		}
	}

	// 2. Elastic Shape Restoration (Hooke's damping towards rest configuration)
	if (params.elasticity > 0.0001) {
		float return_factor = clamp(params.elasticity * params.delta_time, 0.0, 1.0);
		pos = mix(pos, rest_pos, return_factor);
		norm = normalize(mix(norm, normalize(rest_pos), return_factor));
	}

	positions[id].xyz = pos;
	normals[id].xyz = norm;
}