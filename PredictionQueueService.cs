using Microsoft.Extensions.ML;
using Microsoft.ML.Data;
using SkiaSharp;
using System.Diagnostics;
using System.Threading.Channels;

namespace API_DetectAnce
{
    // Background service xử lý các request dự đoán từ hàng đợi
    public class PredictionQueueService : BackgroundService
    {
        private readonly Channel<PredictionRequest> _channel;
        private readonly PredictionEnginePool<DetectAnceModel.ModelInput, DetectAnceModel.ModelOutput> _detectionPool;
        private readonly PredictionEnginePool<AnceClassificationModel.ModelInput, AnceClassificationModel.ModelOutput> _classificationPool;
        private readonly SemaphoreSlim _semaphore;
        private readonly string _imagesFolder;

        public PredictionQueueService(
            PredictionEnginePool<DetectAnceModel.ModelInput, DetectAnceModel.ModelOutput> detectionPool,
            PredictionEnginePool<AnceClassificationModel.ModelInput, AnceClassificationModel.ModelOutput> classificationPool)
        {
            // Giới hạn tối đa 50 request trong hàng đợi
            _channel = Channel.CreateBounded<PredictionRequest>(50);
            _detectionPool = detectionPool;
            _classificationPool = classificationPool;

            // Giới hạn xử lý đồng thời theo số lõi CPU
            _semaphore = new SemaphoreSlim(Environment.ProcessorCount);

            _imagesFolder = Path.Combine(Directory.GetCurrentDirectory(), "datasets");
            Directory.CreateDirectory(_imagesFolder);

            // Chạy task kiểm tra RAM
            //Task.Run(MonitorMemoryUsage);
        }

        public async Task<bool> EnqueueRequest(PredictionRequest request)
        {
            if (!_channel.Writer.TryWrite(request))
            {
                return false; // Hàng đợi đầy, từ chối request
            }
            return true;
        }

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            await foreach (var request in _channel.Reader.ReadAllAsync(stoppingToken))
            {
                await _semaphore.WaitAsync(stoppingToken);
                _ = Task.Run(async () =>
                {
                    try
                    {
                        await ProcessPredictionAsync(request);
                    }
                    finally
                    {
                        // Giải phóng bộ nhớ sau khi xử lý xong mỗi request
                        GC.Collect();
                        GC.WaitForPendingFinalizers();
                        GC.Collect();
                        _semaphore.Release();
                    }
                });
            }
        }

        private async Task ProcessPredictionAsync(PredictionRequest request)
        {
            string filePath = Path.Combine(_imagesFolder, $"{request.RequestId}.jpg");
            float minScore = 0.05f; // 5%
            try
            {
                // Lưu file ảnh vào thư mục datasets
                await using (var fileStream = new FileStream(filePath, FileMode.Create))
                {
                    await request.Image.CopyToAsync(fileStream);
                }

                // Dự đoán bounding boxes
                var inputDetectBox = new DetectAnceModel.ModelInput
                {
                    Image = MLImage.CreateFromFile(filePath)
                };
                var detectBoxData = _detectionPool.Predict(inputDetectBox);
                var bboxes = detectBoxData.PredictedBoundingBoxes ?? Array.Empty<float>();

                var labelSumScores = new Dictionary<string, (float sum, int count)>();
                var details = new List<object>();

                for (var i = 0; i < bboxes.Length; i += 4)
                {
                    var (x1, y1, x2, y2) = (bboxes[i], bboxes[i + 1], bboxes[i + 2], bboxes[i + 3]);

                    // Crop ảnh từ ảnh gốc
                    var croppedImageBytes = CropImageAsByteArray(filePath, x1, y1, x2, y2);

                    // Nhận diện loại mụn
                    var inputDetectLabel = new AnceClassificationModel.ModelInput { ImageSource = croppedImageBytes };
                    var detectLabelData = _classificationPool.Predict(inputDetectLabel);

                    var sortedScores = AnceClassificationModel
                        .GetSortedScoresWithLabels(detectLabelData)
                        .Where(p => p.Key != "N_LoChanLong")
                        .Where(p => p.Value >= minScore)
                        .ToList();

                    var dataDetails = sortedScores.Select(kv => new
                    {
                        type = kv.Key.ToLowerInvariant(),
                        label = MapLabelToDescription(kv.Key),
                        percent = kv.Value
                    }).ToList();

                    details.Add(new { x1, y1, x2, y2, data = dataDetails });

                    foreach (var kv in sortedScores)
                    {
                        if (!labelSumScores.ContainsKey(kv.Key))
                        {
                            labelSumScores[kv.Key] = (kv.Value, 1);
                        }
                        else
                        {
                            var (sum, count) = labelSumScores[kv.Key];
                            labelSumScores[kv.Key] = (sum + kv.Value, count + 1);
                        }
                    }
                }

                var average = labelSumScores
                    .Select(kv => new
                    {
                        type = kv.Key.ToLowerInvariant(),
                        label = MapLabelToDescription(kv.Key),
                        percent = kv.Value.sum / kv.Value.count
                    })
                    .ToList();

                var response = new
                {
                    refId = request.RequestId,
                    average,
                    details
                };

                request.CompletionSource.SetResult(response);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[ERROR] Lỗi xử lý request {request.RequestId}: {ex.Message}");
                request.CompletionSource.SetException(new Exception("Lỗi xử lý ảnh, vui lòng thử lại."));
            }
            finally
            {
                // Nếu không cần giữ lại file ảnh sau khi xử lý, có thể xóa để giải phóng bộ nhớ hệ thống
                //if (File.Exists(filePath))
                //{
                //    try { File.Delete(filePath); }
                //    catch { /* Bỏ qua lỗi nếu không thể xóa file */ }
                //}
            }
        }


        private byte[] CropImageAsByteArray(string originalImagePath, float x1, float y1, float x2, float y2)
        {
            using var input = File.OpenRead(originalImagePath);
            using var originalBitmap = SKBitmap.Decode(input);

            int cropX = (int)Math.Max(0, Math.Min(x1, originalBitmap.Width - 1));
            int cropY = (int)Math.Max(0, Math.Min(y1, originalBitmap.Height - 1));
            int cropW = (int)Math.Max(1, Math.Min(x2, originalBitmap.Width) - cropX);
            int cropH = (int)Math.Max(1, Math.Min(y2, originalBitmap.Height) - cropY);

            using var croppedBitmap = new SKBitmap(cropW, cropH);
            using (var canvas = new SKCanvas(croppedBitmap))
            {
                var srcRect = new SKRect(cropX, cropY, cropX + cropW, cropY + cropH);
                var dstRect = new SKRect(0, 0, cropW, cropH);
                canvas.DrawBitmap(originalBitmap, srcRect, dstRect);
            }

            using var ms = new MemoryStream();
            croppedBitmap.Encode(ms, SKEncodedImageFormat.Png, 100);
            return ms.ToArray();
        }

        private string MapLabelToDescription(string label) =>
            label switch
            {
                "MunTrungCa" => "Mụn trứng cá",
                "MunDauDen" => "Mụn đầu đen",
                "MunDauTrang" => "Mụn đầu trắng",
                "MunThit" => "Mụn thịt",
                "MunMu" => "Mụn mủ",
                "MunCam_MunBaNhon" => "Mụn cám/Mụn bã nhờn",
                "MunNotNang_MunBoc" => "Mụn nốt nang/Mụn bọc",
                "MunDinhRau_DauDinh" => "Mụn đỉnh râu/Đầu đỉnh",
                _ => "Loại mụn khác"
            };


        //private async Task MonitorMemoryUsage()
        //{
        //    while (true)
        //    {
        //        await Task.Delay(TimeSpan.FromSeconds(10));

        //        long memoryUsed = GetCurrentProcessMemory();
        //        long totalMemory = GetTotalSystemRAM();

        //        Console.WriteLine($"[Memory Monitor] RAM: {memoryUsed} MB / {totalMemory} MB");

        //        if (memoryUsed > 0.98 * totalMemory)
        //        {
        //            Console.WriteLine("[Memory Monitor] RAM vượt giới hạn! Kích hoạt GC...");
        //            GC.Collect();
        //            GC.WaitForPendingFinalizers();
        //            GC.Collect();
        //        }
        //    }
        //}

        //private static long GetTotalSystemRAM()
        //{
        //    string[] lines = File.ReadAllLines("/proc/meminfo");
        //    long memTotalKb = 0;

        //    foreach (var line in lines)
        //    {
        //        if (line.StartsWith("MemTotal"))
        //        {
        //            memTotalKb = long.Parse(line.Split(':')[1].Trim().Split(' ')[0]);
        //            break;
        //        }
        //    }

        //    return memTotalKb / 1024; // Đổi KB -> MB
        //}

        //private static long GetCurrentProcessMemory()
        //{
        //    return Process.GetCurrentProcess().WorkingSet64 / (1024 * 1024); // MB
        //}


    }


}
