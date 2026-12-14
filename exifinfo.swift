import Foundation
import ImageIO
// Prints focal|fnumber|lens|exposure|iso from a RAW/JPEG (ImageIO; works on fresh files, no Spotlight).
let u = URL(fileURLWithPath: CommandLine.arguments[1])
guard let src = CGImageSourceCreateWithURL(u as CFURL, nil),
      let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any] else { exit(1) }
let ex = p[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
let aux = p[kCGImagePropertyExifAuxDictionary as String] as? [String: Any] ?? [:]
let iso = (ex[kCGImagePropertyExifISOSpeedRatings as String] as? [Any])?.first ?? ""
let lens = ex[kCGImagePropertyExifLensModel as String] ?? aux[kCGImagePropertyExifAuxLensModel as String] ?? ""
print("\(ex[kCGImagePropertyExifFocalLength as String] ?? "")|\(ex[kCGImagePropertyExifFNumber as String] ?? "")|\(lens)|\(ex[kCGImagePropertyExifExposureTime as String] ?? "")|\(iso)")
