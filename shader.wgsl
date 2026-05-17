@group(0) @binding(0) var velocityIn: texture_2d<f32>;
@group(0) @binding(1) var velocityOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var pressureIn: texture_2d<f32>;
@group(0) @binding(3) var pressureOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var divergence: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var linearSampler: sampler;
@group(0) @binding(7) var dyeIn: texture_2d<f32>;
@group(0) @binding(8) var dyeOut: texture_storage_2d<rgba16float, write>;

struct Params {
    deltaTime: f32,
    viscosity: f32,
    dissipation: f32,
    gridSize: vec2<f32>,
    mousePos: vec2<f32>,
    mouseForce: vec2<f32>,
    mouseRadius: f32,
    dyeColor: vec3<f32>,
};

fn sampleVelocity(uv: vec2<f32>) -> vec2<f32> {
    let clampedUV = clamp(uv, vec2<f32>(0.5) / params.gridSize, vec2<f32>(1.0) - vec2<f32>(0.5) / params.gridSize);
    return textureSampleLevel(velocityIn, linearSampler, clampedUV, 0.0).xy;
}

fn samplePressure(uv: vec2<f32>) -> f32 {
    let clampedUV = clamp(uv, vec2<f32>(0.5) / params.gridSize, vec2<f32>(1.0) - vec2<f32>(0.5) / params.gridSize);
    return textureSampleLevel(pressureIn, linearSampler, clampedUV, 0.0).x;
}

fn sampleDye(uv: vec2<f32>) -> vec3<f32> {
    let clampedUV = clamp(uv, vec2<f32>(0.5) / params.gridSize, vec2<f32>(1.0) - vec2<f32>(0.5) / params.gridSize);
    return textureSampleLevel(dyeIn, linearSampler, clampedUV, 0.0).rgb;
}

@compute @workgroup_size(16, 16)
fn advection(@builtin(global_invocation_id) id: vec3<u32>) {
    let coord = vec2<i32>(id.xy);
    if (coord.x >= i32(params.gridSize.x) || coord.y >= i32(params.gridSize.y)) {
        return;
    }

    let uv = (vec2<f32>(coord) + 0.5) / params.gridSize;
    let vel = sampleVelocity(uv);
    
    let backPos = uv - vel * params.deltaTime;
    let halfTexel = vec2<f32>(0.5) / params.gridSize;
    let clampedPos = clamp(backPos, halfTexel, vec2<f32>(1.0) - halfTexel);
    
    let result = textureSampleLevel(velocityIn, linearSampler, clampedPos, 0.0).xy * params.dissipation;
    let dyeResult = textureSampleLevel(dyeIn, linearSampler, clampedPos, 0.0).rgb * params.dissipation;
    
    textureStore(velocityOut, coord, vec4<f32>(result, 0.0, 1.0));
    textureStore(dyeOut, coord, vec4<f32>(dyeResult, 1.0));
}

@compute @workgroup_size(16, 16)
fn diffusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let coord = vec2<i32>(id.xy);
    if (coord.x >= i32(params.gridSize.x) || coord.y >= i32(params.gridSize.y)) {
        return;
    }

    let uv = (vec2<f32>(coord) + 0.5) / params.gridSize;
    let center = textureLoad(velocityIn, coord, 0).xy;
    
    let left = sampleVelocity(uv + vec2<f32>(-1.0, 0.0) / params.gridSize);
    let right = sampleVelocity(uv + vec2<f32>(1.0, 0.0) / params.gridSize);
    let up = sampleVelocity(uv + vec2<f32>(0.0, -1.0) / params.gridSize);
    let down = sampleVelocity(uv + vec2<f32>(0.0, 1.0) / params.gridSize);
    
    let alpha = params.deltaTime * params.viscosity * 4.0;
    let result = (center + alpha * (left + right + up + down) / 4.0) / (1.0 + alpha);
    
    textureStore(velocityOut, coord, vec4<f32>(result, 0.0, 1.0));
}

@compute @workgroup_size(16, 16)
fn divergence(@builtin(global_invocation_id) id: vec3<u32>) {
    let coord = vec2<i32>(id.xy);
    if (coord.x >= i32(params.gridSize.x) || coord.y >= i32(params.gridSize.y)) {
        return;
    }

    let uv = (vec2<f32>(coord) + 0.5) / params.gridSize;
    
    let left = sampleVelocity(uv + vec2<f32>(-1.0, 0.0) / params.gridSize);
    let right = sampleVelocity(uv + vec2<f32>(1.0, 0.0) / params.gridSize);
    let up = sampleVelocity(uv + vec2<f32>(0.0, -1.0) / params.gridSize);
    let down = sampleVelocity(uv + vec2<f32>(0.0, 1.0) / params.gridSize);
    
    let div = ((right.x - left.x) + (down.y - up.y)) * 0.5;
    
    textureStore(divergence, coord, vec4<f32>(div, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(16, 16)
fn pressureSolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let coord = vec2<i32>(id.xy);
    if (coord.x >= i32(params.gridSize.x) || coord.y >= i32(params.gridSize.y)) {
        return;
    }

    let uv = (vec2<f32>(coord) + 0.5) / params.gridSize;
    let div = textureLoad(divergence, coord, 0).x;
    
    let left = samplePressure(uv + vec2<f32>(-1.0, 0.0) / params.gridSize);
    let right = samplePressure(uv + vec2<f32>(1.0, 0.0) / params.gridSize);
    let up = samplePressure(uv + vec2<f32>(0.0, -1.0) / params.gridSize);
    let down = samplePressure(uv + vec2<f32>(0.0, 1.0) / params.gridSize);
    
    let pressure = (left + right + up + down - div) / 4.0;
    
    textureStore(pressureOut, coord, vec4<f32>(pressure, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(16, 16)
fn gradientSubtract(@builtin(global_invocation_id) id: vec3<u32>) {
    let coord = vec2<i32>(id.xy);
    if (coord.x >= i32(params.gridSize.x) || coord.y >= i32(params.gridSize.y)) {
        return;
    }

    let uv = (vec2<f32>(coord) + 0.5) / params.gridSize;
    let vel = textureLoad(velocityIn, coord, 0).xy;
    
    let left = samplePressure(uv + vec2<f32>(-1.0, 0.0) / params.gridSize);
    let right = samplePressure(uv + vec2<f32>(1.0, 0.0) / params.gridSize);
    let up = samplePressure(uv + vec2<f32>(0.0, -1.0) / params.gridSize);
    let down = samplePressure(uv + vec2<f32>(0.0, 1.0) / params.gridSize);
    
    let grad = vec2<f32>(right - left, down - up) * 0.5;
    let result = vel - grad;
    
    textureStore(velocityOut, coord, vec4<f32>(result, 0.0, 1.0));
}

@compute @workgroup_size(16, 16)
fn addForce(@builtin(global_invocation_id) id: vec3<u32>) {
    let coord = vec2<i32>(id.xy);
    if (coord.x >= i32(params.gridSize.x) || coord.y >= i32(params.gridSize.y)) {
        return;
    }

    let uv = (vec2<f32>(coord) + 0.5) / params.gridSize;
    let vel = textureLoad(velocityIn, coord, 0).xy;
    let dye = textureLoad(dyeIn, coord, 0).rgb;
    
    let delta = uv - params.mousePos;
    let dist = length(delta);
    let radius = params.mouseRadius;
    
    if (dist < radius) {
        let falloff = 1.0 - dist / radius;
        let force = params.mouseForce * falloff * falloff;
        let velResult = vel + force * params.deltaTime;
        let dyeResult = mix(dye, params.dyeColor, falloff * falloff);
        
        textureStore(velocityOut, coord, vec4<f32>(velResult, 0.0, 1.0));
        textureStore(dyeOut, coord, vec4<f32>(dyeResult, 1.0));
    } else {
        textureStore(velocityOut, coord, vec4<f32>(vel, 0.0, 1.0));
        textureStore(dyeOut, coord, vec4<f32>(dye, 1.0));
    }
}

@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0)
    );
    return vec4<f32>(pos[vertexIndex], 0.0, 1.0);
}

@group(0) @binding(0) var dyeTex: texture_2d<f32>;
@group(0) @binding(1) var dyeSampler: sampler;

@fragment
fn fragmentMain(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = fragCoord.xy / vec2<f32>(textureDimensions(dyeTex));
    let dye = textureSample(dyeTex, dyeSampler, uv).rgb;
    return vec4<f32>(dye, 1.0);
}
