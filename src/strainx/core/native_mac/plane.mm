#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>

static id<MTLDevice> gpu;
static id<MTLComputePipelineState> pipeline;
static id<MTLCommandQueue> queue;
static const char *source=R"shader(
#include <metal_stdlib>
using namespace metal;
kernel void plane(device const float2 *v [[buffer(0)]],
                  device const int *tags [[buffer(1)]],
                  device float4 *out [[buffer(2)]],
                  constant int4 &dims [[buffer(3)]],
                  uint tid [[thread_position_in_grid]]) {
    int w=dims.x,h=dims.y,r=dims.z,i=int(tid);
    if (i>=w*h) return;
    out[i]=float4(NAN);
    if (tags[i]==0) return;
    int x=i%w,y=i/w;
    float n=0,sx=0,sy=0,xx=0,xy=0,yy=0;
    float2 sum=float2(0.f),bx=float2(0.f),by=float2(0.f);
    for(int dy=max(-r,-y);dy<=min(r,h-1-y);++dy) {
        for(int dx=max(-r,-x);dx<=min(r,w-1-x);++dx) {
            int j=i+dy*w+dx;
            if (tags[i]!=tags[j]) continue;
            float a=float(dx),b=float(dy);
            float2 delta=v[j]-v[i];
            n+=1; sx+=a; sy+=b; xx+=a*a; xy+=a*b; yy+=b*b;
            sum+=delta; bx+=a*delta; by+=b*delta;
        }
    }
    if(n<6) return;
    xx-=sx*sx/n; yy-=sy*sy/n; xy-=sx*sy/n;
    float det=xx*yy-xy*xy;
    if(det<=1.e-6f*max(1.f,xx*yy)) return;
    bx-=sum*(sx/n); by-=sum*(sy/n);
    float2 gx=(yy*bx-xy*by)/det,gy=(xx*by-xy*bx)/det;
    out[i]=float4(gx.x,gy.x,gx.y,gy.y);
}
)shader";

extern "C" int start() {
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu) return 1;
        queue=[gpu newCommandQueue];
        MTLCompileOptions *opt=[MTLCompileOptions new];
        opt.fastMathEnabled=NO;
        NSError *err=nil;
        id<MTLLibrary> lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
            options:opt error:&err];
        if(!lib) { NSLog(@"%@",err); return 2; }
        id<MTLFunction> fn=[lib newFunctionWithName:@"plane"];
        if(!fn || !queue) return 3;
        pipeline=[gpu newComputePipelineStateWithFunction:fn error:&err];
        if(!pipeline) { NSLog(@"%@",err); return 4; }
        return 0;
    }
}
extern "C" int fit(const void *v,const void *labels,void *out,int w,int h,int r) {
    @autoreleasepool {
        size_t n=size_t(w)*h;
        id<MTLBuffer> a=[gpu newBufferWithBytes:v length:8*n options:MTLResourceStorageModeShared];
        id<MTLBuffer> b=[gpu newBufferWithBytes:labels length:4*n options:MTLResourceStorageModeShared];
        id<MTLBuffer> c=[gpu newBufferWithLength:16*n options:MTLResourceStorageModeShared];
        if(!a || !b || !c) return 5;
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!enc) return 6;
        int dims[4]={w,h,r,0};
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:c offset:0 atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        NSUInteger width=pipeline.threadExecutionWidth;
        [enc dispatchThreadgroups:MTLSizeMake((n+width-1)/width,1,1)
            threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        [enc endEncoding];
        [cmd commit]; [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) return 7;
        memcpy(out,c.contents,16*n);
        return 0;
    }
}
