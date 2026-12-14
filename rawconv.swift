import CoreImage
import Foundation
let a=CommandLine.arguments
let f=CIRAWFilter(imageURL: URL(fileURLWithPath: a[1]))!
f.boostAmount=0; f.boostShadowAmount=0; f.baselineExposure=0; f.exposure=0
f.isGamutMappingEnabled=false; f.luminanceNoiseReductionAmount=0; f.colorNoiseReductionAmount=0; f.sharpnessAmount=0; f.contrastAmount=0; f.detailAmount=0
f.neutralTemperature=4500; f.neutralTint=0
let img=f.outputImage!
let cs=CGColorSpace(name: CGColorSpace.linearSRGB)!
let ctx=CIContext(options:[.workingColorSpace:cs])
try! ctx.writeTIFFRepresentation(of: img, to: URL(fileURLWithPath:a[2]), format: .RGBA16, colorSpace: cs, options:[:])
print(img.extent)
