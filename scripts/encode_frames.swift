// Turn still frames into an H.264 .mp4 with macOS's built-in encoder (no ffmpeg needed).
// Usage: encode_frames <list.txt> <out.mp4> <fps> <bits per second> [audio.m4a]
// Each line of list.txt is "<image path>\t<number of video frames to hold it>".
import AVFoundation
import CoreGraphics
import ImageIO

let args = CommandLine.arguments
guard args.count >= 5, let fps = Int32(args[3]), let bitRate = Int(args[4]) else { fatalError("usage: encode_frames list out fps bitrate [audio]") }
let rows = try! String(contentsOfFile: args[1], encoding: .utf8).split(separator: "\n").map { line -> (String, Int) in
    let p = line.split(separator: "\t"); return (String(p[0]), Int(p[1])!)
}
func load(_ path: String) -> CGImage {
    let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil)!
    return CGImageSourceCreateImageAtIndex(src, 0, nil)!
}
let first = load(rows[0].0), w = first.width, h = first.height
let final = URL(fileURLWithPath: args[2])
let out = args.count > 5 ? final.deletingLastPathComponent().appendingPathComponent("silent.mp4") : final
try? FileManager.default.removeItem(at: out)
let writer = try! AVAssetWriter(outputURL: out, fileType: .mp4)
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
    AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2],
    AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: bitRate,
                                      AVVideoMaxKeyFrameIntervalKey: Int(fps) * 4,
                                      AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]])
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
writer.shouldOptimizeForNetworkUse = true
writer.add(input)
writer.startWriting()
writer.startSession(atSourceTime: .zero)
var n: Int64 = 0
for (path, hold) in rows {
    autoreleasepool {
        let image = load(path)
        var buffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &buffer)
        let b = buffer!
        CVPixelBufferLockBaseAddress(b, [])
        let ctx = CGContext(data: CVPixelBufferGetBaseAddress(b), width: w, height: h, bitsPerComponent: 8,
                            bytesPerRow: CVPixelBufferGetBytesPerRow(b), space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        CVPixelBufferUnlockBaseAddress(b, [])
        for _ in 0..<hold {
            while !input.isReadyForMoreMediaData { usleep(2000) }
            if !adaptor.append(b, withPresentationTime: CMTime(value: n, timescale: fps)) {
                fatalError("append failed: \(String(describing: writer.error))")
            }
            n += 1
        }
    }
}
input.markAsFinished()
writer.endSession(atSourceTime: CMTime(value: n, timescale: fps))
let done = DispatchSemaphore(value: 0)
writer.finishWriting { done.signal() }
done.wait()
guard writer.status == .completed else { fatalError("\(String(describing: writer.error))") }
print("\(w)x\(h), \(n) frames, \(Double(n) / Double(fps)) s")

// Add the narration without re-encoding the picture.
if args.count > 5 {
    let mix = AVMutableComposition()
    for (path, kind) in [(out, AVMediaType.video), (URL(fileURLWithPath: args[5]), .audio)] {
        let asset = AVURLAsset(url: path)
        let track = asset.tracks(withMediaType: kind)[0]
        try! mix.addMutableTrack(withMediaType: kind, preferredTrackID: kCMPersistentTrackID_Invalid)!
            .insertTimeRange(track.timeRange, of: track, at: .zero)
    }
    try? FileManager.default.removeItem(at: final)
    let job = AVAssetExportSession(asset: mix, presetName: AVAssetExportPresetPassthrough)!
    job.outputURL = final
    job.outputFileType = .mp4
    job.shouldOptimizeForNetworkUse = true
    job.exportAsynchronously { done.signal() }
    done.wait()
    guard job.status == .completed else { fatalError("\(String(describing: job.error))") }
}
