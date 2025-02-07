using Microsoft.Extensions.ML;
using Microsoft.ML.Data;
using SkiaSharp;
using System.Threading.Channels;

namespace API_DetectAnce
{
    // Background service xử lý các request dự đoán từ hàng đợi
    public class PredictionQueueService : BackgroundService
    {
        private readonly Channel<PredictionRequest> _channel;
        private readonly PredictionEnginePool<DetectAnceModel.ModelInput, DetectAnceModel.ModelOutput> _detectionPool;
        private readonly PredictionEnginePool<AnceClassificationModel.ModelInput, AnceClassificationModel.ModelOutput> _classificationPool;
        // Giới hạn số lượng request xử lý đồng thời, ví dụ 5
        private readonly SemaphoreSlim _semaphore = new SemaphoreSlim(10);
        private readonly string _imagesFolder;

        public PredictionQueueService(
            PredictionEnginePool<DetectAnceModel.ModelInput, DetectAnceModel.ModelOutput> detectionPool,
            PredictionEnginePool<AnceClassificationModel.ModelInput, AnceClassificationModel.ModelOutput> classificationPool)
        {
            _channel = Channel.CreateUnbounded<PredictionRequest>();
            _detectionPool = detectionPool;
            _classificationPool = classificationPool;
            _imagesFolder = Path.Combine(Directory.GetCurrentDirectory(), "datasets");
            Directory.CreateDirectory(_imagesFolder);
        }

        public async Task EnqueueRequest(PredictionRequest request)
        {
            await _channel.Writer.WriteAsync(request);
        }

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            // Liên tục đọc từ channel cho đến khi service bị hủy
            await foreach (var request in _channel.Reader.ReadAllAsync(stoppingToken))
            {
                await _semaphore.WaitAsync(stoppingToken);
                _ = ProcessPredictionAsync(request)
                    .ContinueWith(t => _semaphore.Release());
            }
        }

        // Hàm xử lý dự đoán cho mỗi request
        private async Task ProcessPredictionAsync(PredictionRequest request)
        {
            try
            {
                // Lưu file ảnh vào thư mục datasets với tên duy nhất
                var uniqueFileName = request.RequestId;
                var filePath = Path.Combine(_imagesFolder, uniqueFileName + ".jpg");
                await using (var fileStream = new FileStream(filePath, FileMode.Create))
                {
                    await request.Image.CopyToAsync(fileStream);
                }

                // Gọi model detection để lấy bounding boxes
                var inputDetectBox = new DetectAnceModel.ModelInput
                {
                    Image = MLImage.CreateFromFile(filePath)
                };
                var detectBoxData = _detectionPool.Predict(inputDetectBox);
                var bboxes = detectBoxData.PredictedBoundingBoxes ?? Array.Empty<float>();

                var labelSumScores = new Dictionary<string, (float sum, int count)>();
                var details = new List<object>();

                // Duyệt qua các bounding box và gọi model classification
                for (var i = 0; i < bboxes.Length; i += 4)
                {
                    var (x1, y1, x2, y2) = (bboxes[i], bboxes[i + 1], bboxes[i + 2], bboxes[i + 3]);
                    var croppedImageBytes = CropImageAsByteArray(filePath, x1, y1, x2, y2);

                    var inputDetectLabel = new AnceClassificationModel.ModelInput { ImageSource = croppedImageBytes };
                    var detectLabelData = _classificationPool.Predict(inputDetectLabel);

                    var sortedScores = AnceClassificationModel
                        .GetSortedScoresWithLabels(detectLabelData)
                        .Where(p => p.Key != "N_LoChanLong")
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
                    refId = uniqueFileName,
                    average,
                    details
                };

                // Trả kết quả về cho endpoint thông qua TaskCompletionSource
                request.CompletionSource.SetResult(response);
            }
            catch (Exception ex)
            {
                request.CompletionSource.SetException(ex);
            }
        }

        // Hàm crop ảnh sử dụng SkiaSharp, trả về mảng byte của ảnh đã cắt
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
            using var wstream = new SKManagedWStream(ms);
            croppedBitmap.Encode(wstream, SKEncodedImageFormat.Png, 100);
            return ms.ToArray();
        }

        // Hàm ánh xạ nhãn sang mô tả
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
    }

}
