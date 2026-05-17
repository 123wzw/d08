export class FluidRenderer {
    constructor(device, context, presentationFormat, canvasSize) {
        this.device = device;
        this.context = context;
        this.renderPipeline = null;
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

    configureCanvas() {
        this.context.configure({
            device: this.device,
            format: this.presentationFormat,
            alphaMode: 'premultiplied',
        });
    }

    async initPipeline() {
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

    createBindGroup(velocityTexture) {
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

    render(dyeTexture, commandEncoder) {
        if (!this.renderPipeline) {
            console.warn('Render pipeline not initialized yet');
            return;
        }

        const bindGroup = this.createBindGroup(dyeTexture);
        if (!bindGroup) return;

        const renderPassDescriptor = {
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

    async waitForPipeline() {
        while (!this.renderPipeline) {
            await new Promise(resolve => setTimeout(resolve, 10));
        }
    }

    resize(width, height) {
        this.canvasSize = { width, height };
    }
}
