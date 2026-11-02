shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;

// Dynamic RGBA32F data texture containing deformed positions (rows 0..H/2-1) and normals (rows H/2..H-1)
uniform sampler2D gpu_data_tex : filter_nearest, repeat_disable;
uniform int tex_width = 1024;
uniform int norm_row_offset = 64;
uniform bool use_gpu_data = true;

uniform vec3 albedo_color : source_color = vec3(0.85, 0.82, 0.78);
uniform float roughness_val : hint_range(0.0, 1.0) = 0.4;
uniform float metallic_val : hint_range(0.0, 1.0) = 0.05;

void vertex() {
	if (use_gpu_data) {
		// Retrieve exact vertex index encoded in UV2.x during mesh initialization
		int vid = int(round(UV2.x));
		int col = vid % tex_width;
		int row = vid / tex_width;

		VERTEX = texelFetch(gpu_data_tex, ivec2(col, row), 0).xyz;
		NORMAL = normalize(texelFetch(gpu_data_tex, ivec2(col, row + norm_row_offset), 0).xyz);
	}
}

void fragment() {
	ALBEDO = albedo_color;
	ROUGHNESS = roughness_val;
	METALLIC = metallic_val;
}