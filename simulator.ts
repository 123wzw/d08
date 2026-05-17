export interface FluidParams {
    deltaTime: number;
    viscosity: number;
    dissipation: number;
    gridSize: { x: number; y: number };
    mousePos: { x: number; y: number };
    mouseForce: { x: number; y: number };
    mouseRadius: number;
    dyeColor: { x: number; y: number; z: number };
}

interface GPUBufferPair {
    read: GPUTexture;
    write: GPUTexture;
}

interface SwapOptions {
    velocity: boolean;
    dye: boolean;
}

export class FluidSimulator {
    private device: GPUDevice;
    private gridSize: { x: number; y: number };
    private velocityBuffers: GPUBufferPair;
    private pressureBuffers: GPUBufferPair;
    private dyeBuffers: GPUBufferPair;
    private divergenceTexture: GPUTexture;
    private paramsBuffer: GPUBuffer;
    private linearSampler: GPUSampler;
    private computePipelines: Map<string, GPUComputePipeline> = new Map();
    private bindGroups: Map<string, GPUBindGroup> = new Map();
    private params: FluidParams;

    constructor(device: GPUDevice, gridSize: { x: number; y: number }) {
        this.device = device;
        this.gridSize = gridSize;
        this.params = {
            deltaTime: 0.016,
            viscosity: 0.1,
            dissipation: 0.99,
            gridSize: gridSize,
            mousePos: { x: 0.5, y: 0.5 },
            mouseForce: { x: 0, y: 0 },
            mouseRadius: 0.1,
            dyeColor: { x: 0.0, y: 0.6, z: 1.0 },
        };

        this.initTextures();
        this.initBuffers();
        this.initSamplers();
        this.initPipelines();
        this.initBindGroups();
    }

    private initTextures() {
        const textureDesc: GPUTextureDescriptor = {
            size: [this.gridSize.x, this.gridSize.y],
            format: 'rgba16float',
            usage:
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.STORAGE_BINDING |
                GPUTextureUsage.COPY_DST,
        };

        this.velocityBuffers = {
            read: this.device.createTexture(textureDesc),
            write: this.device.createTexture(textureDesc),
        };

        this.pressureBuffers = {
            read: this.device.createTexture(textureDesc),
            write: this.device.createTexture(textureDesc),
        };

        this.dyeBuffers = {
            read: this.device.createTexture(textureDesc),
            write: this.device.createTexture(textureDesc),
        };

        this.divergenceTexture = this.device.createTexture(textureDesc);
    }

    private initBuffers() {
        const paramsData = new Float32Array(16);
        this.updateParamsBuffer(paramsData);
        
        this.paramsBuffer = this.device.createBuffer({
            size: paramsData.byteLength,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        
        this.device.queue.writeBuffer(this.paramsBuffer, 0, paramsData);
    }

    private initSamplers() {
        this.linearSampler = this.device.createSampler({
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'clamp-to-edge',
            addressModeV: 'clamp-to-edge',
            addressModeW: 'clamp-to-edge',
        });
    }

    private updateParamsBuffer(data: Float32Array) {
        data[0] = this.params.deltaTime;
        data[1] = this.params.viscosity;
        data[2] = this.params.dissipation;
        data[3] = this.params.gridSize.x;
        data[4] = this.params.gridSize.y;
        data[5] = this.params.mousePos.x;
        data[6] = this.params.mousePos.y;
        data[7] = this.params.mouseForce.x;
        data[8] = this.params.mouseForce.y;
        data[9] = this.params.mouseRadius;
        data[10] = this.params.dyeColor.x;
        data[11] = this.params.dyeColor.y;
        data[12] = this.params.dyeColor.z;
    }

    private async initPipelines() {
        const shaderCode = await fetch('shader.wgsl').then(r => r.text());
        const shaderModule = this.device.createShaderModule({ code: shaderCode });

        const computeEntryPoints = ['advection', 'diffusion', 'divergence', 'pressureSolve', 'gradientSubtract', 'addForce'];

        for (const entryPoint of computeEntryPoints) {
            const pipeline = this.device.createComputePipeline({
                layout: 'auto',
                compute: {
                    module: shaderModule,
                    entryPoint,
                },
            });
            this.computePipelines.set(entryPoint, pipeline);
        }
    }

    private initBindGroups() {
    }

    private createBindGroupForPass(passName: string) {
        const pipeline = this.computePipelines.get(passName);
        if (!pipeline) return null;

        const entries: GPUBindGroupEntry[] = [
            {
                binding: 0,
                resource: this.velocityBuffers.read.createView(),
            },
            {
                binding: 1,
                resource: this.velocityBuffers.write.createView(),
            },
            {
                binding: 2,
                resource: this.pressureBuffers.read.createView(),
            },
            {
                binding: 3,
                resource: this.pressureBuffers.write.createView(),
            },
            {
                binding: 4,
                resource: this.divergenceTexture.createView(),
            },
            {
                binding: 5,
                resource: { buffer: this.paramsBuffer },
            },
            {
                binding: 6,
                resource: this.linearSampler,
            },
            {
                binding: 7,
                resource: this.dyeBuffers.read.createView(),
            },
            {
                binding: 8,
                resource: this.dyeBuffers.write.createView(),
            },
        ];

        return this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries,
        });
    }

    private swapVelocityBuffers() {
        const temp = this.velocityBuffers.read;
        this.velocityBuffers.read = this.velocityBuffers.write;
        this.velocityBuffers.write = temp;
    }

    private swapPressureBuffers() {
        const temp = this.pressureBuffers.read;
        this.pressureBuffers.read = this.pressureBuffers.write;
        this.pressureBuffers.write = temp;
    }

    private swapDyeBuffers() {
        const temp = this.dyeBuffers.read;
        this.dyeBuffers.read = this.dyeBuffers.write;
        this.dyeBuffers.write = temp;
    }

    private dispatchCompute(
        commandEncoder: GPUCommandEncoder,
        passName: string,
        swapAfter: SwapOptions = { velocity: false, dye: false }
    ) {
        const bindGroup = this.createBindGroupForPass(passName);
        if (!bindGroup) return;

        const pipeline = this.computePipelines.get(passName);
        if (!pipeline) return;

        const passEncoder = commandEncoder.beginComputePass();
        passEncoder.setPipeline(pipeline);
        passEncoder.setBindGroup(0, bindGroup);
        
        const workgroupSize = 16;
        const workgroupsX = Math.ceil(this.gridSize.x / workgroupSize);
        const workgroupsY = Math.ceil(this.gridSize.y / workgroupSize);
        passEncoder.dispatchWorkgroups(workgroupsX, workgroupsY);
        
        passEncoder.end();

        if (swapAfter.velocity) {
            this.swapVelocityBuffers();
        }
        if (swapAfter.dye) {
            this.swapDyeBuffers();
        }
    }

    public step(commandEncoder: GPUCommandEncoder) {
        const paramsData = new Float32Array(16);
        this.updateParamsBuffer(paramsData);
        this.device.queue.writeBuffer(this.paramsBuffer, 0, paramsData);

        if (this.params.mouseForce.x !== 0 || this.params.mouseForce.y !== 0) {
            this.dispatchCompute(commandEncoder, 'addForce', { velocity: true, dye: true });
        }

        for (let i = 0; i < 4; i++) {
            this.dispatchCompute(commandEncoder, 'diffusion', { velocity: true, dye: false });
        }

        this.dispatchCompute(commandEncoder, 'advection', { velocity: true, dye: true });

        this.dispatchCompute(commandEncoder, 'divergence', { velocity: false, dye: false });

        for (let i = 0; i < 20; i++) {
            this.dispatchCompute(commandEncoder, 'pressureSolve', { velocity: false, dye: false });
            this.swapPressureBuffers();
        }

        this.dispatchCompute(commandEncoder, 'gradientSubtract', { velocity: true, dye: false });

        this.params.mouseForce = { x: 0, y: 0 };
    }

    public setMousePosition(x: number, y: number) {
        this.params.mousePos = { x, y };
    }

    public addMouseForce(dx: number, dy: number) {
        this.params.mouseForce.x += dx;
        this.params.mouseForce.y += dy;
    }

    public setViscosity(viscosity: number) {
        this.params.viscosity = viscosity;
    }

    public getViscosity(): number {
        return this.params.viscosity;
    }

    public setDyeColor(r: number, g: number, b: number) {
        this.params.dyeColor = { x: r, y: g, z: b };
    }

    public getDyeColor(): { x: number; y: number; z: number } {
        return this.params.dyeColor;
    }

    public getVelocityTexture(): GPUTexture {
        return this.velocityBuffers.read;
    }

    public getDyeTexture(): GPUTexture {
        return this.dyeBuffers.read;
    }

    public getGridSize(): { x: number; y: number } {
        return this.gridSize;
    }

    public async waitForPipelines() {
        while (this.computePipelines.size === 0) {
            await new Promise(resolve => setTimeout(resolve, 10));
        }
    }
}
