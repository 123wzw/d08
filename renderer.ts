export class FluidRenderer {
    private device: GPUDevice;
    private context: GPUCanvasContext;
    private renderPipeline: GPURenderPipeline | null = null;
    private sampler: GPUSampler;
    private bindGroup: GPUBindGroup | null = null;
    private presentationFormat: GPUTextureFormat;
    private canvasSize: { width: number; height: number };

    constructor(
        device: GPUDevice,
        context: GPUCanvasContext,
        presentationFormat: GPUTextureFormat,
        canvasSize: { width: number; height: number }
    ) {
        this.device = device;
        this.context = context;
        this.presentationFormat = presentationFormat;
        this.canvasSize = canvasSize;

        this.sampler = device.createSampler({
            minFilter: 'linear',
            magFilter: 'linear',
            addressModeU: 'clamp-to-edge',
            addressModeV: 'clamp-to-edge',
            addressModeW: 'clamp-to-edge',
        });

        this.configureCanvas();
        this.initPipeline();
    }

    private configureCanvas() {
        this.context.configure({
            device: this.device,
            format: this.presentationFormat,
            alphaMode: 'premultiplied',
        });
    }

    private async initPipeline() {
        const shaderCode = await fetch('shader.wgsl').then(r => r.text());
        const shaderModule = this.device.createShaderModule({ code: shaderCode });

        this.renderPipeline = this.device.createRenderPipeline({
            layout: 'auto',
            vertex: {
                module: shaderModule,
                entryPoint: 'vertexMain',
            },
            fragment: {
                module: shaderModule,
                entryPoint: 'fragmentMain',
                targets: [
                    {
                        format: this.presentationFormat,
                    },
                ],
            },
            primitive: {
                topology: 'triangle-list',
            },
        });
    }

    private createBindGroup(velocityTexture: GPUTexture) {
        if (!this.renderPipeline) return null;

        return this.device.createBindGroup({
            layout: this.renderPipeline.getBindGroupLayout(0),
            entries: [
                {
                    binding: 0,
                    resource: velocityTexture.createView(),
                },
                {
                    binding: 1,
                    resource: this.sampler,
                },
            ],
        });
    }

    public render(dyeTexture: GPUTexture, commandEncoder: GPUCommandEncoder) {
        if (!this.renderPipeline) {
            console.warn('Render pipeline not initialized yet');
            return;
        }

        const bindGroup = this.createBindGroup(dyeTexture);
        if (!bindGroup) return;

        const renderPassDescriptor: GPURenderPassDescriptor = {
            colorAttachments: [
                {
                    view: this.context.getCurrentTexture().createView(),
                    clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
                    loadOp: 'clear',
                    storeOp: 'store',
                },
            ],
        };

        const passEncoder = commandEncoder.beginRenderPass(renderPassDescriptor);
        passEncoder.setPipeline(this.renderPipeline);
        passEncoder.setBindGroup(0, bindGroup);
        passEncoder.draw(6);
        passEncoder.end();
    }

    public async waitForPipeline() {
        while (!this.renderPipeline) {
            await new Promise(resolve => setTimeout(resolve, 10));
        }
    }

    public resize(width: number, height: number) {
        this.canvasSize = { width, height };
    }
}
