using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.ML;
using Microsoft.OpenApi.Models;
using Microsoft.ML.Data;
using API_DetectAnce;
using System.IO;
using System.Threading.Tasks;
using System;
using System.Linq;
using System.Collections.Generic;
using SkiaSharp;

var builder = WebApplication.CreateBuilder(args);

// Đăng ký model detection
builder.Services.AddPredictionEnginePool<DetectAnceModel.ModelInput, DetectAnceModel.ModelOutput>()
    .FromFile("DetectAnceModel.mlnet");

// Đăng ký model classification
builder.Services.AddPredictionEnginePool<AnceClassificationModel.ModelInput, AnceClassificationModel.ModelOutput>()
    .FromFile("AnceClassificationModel.mlnet");

builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen(c =>
{
    c.SwaggerDoc("v1", new OpenApiInfo { Title = "My API", Description = "Docs for my API", Version = "v1" });
});

// Đăng ký PredictionQueueService và background service của nó
builder.Services.AddSingleton<PredictionQueueService>();
builder.Services.AddHostedService(provider => provider.GetRequiredService<PredictionQueueService>());


var app = builder.Build();
app.UseSwagger();

if (app.Environment.IsDevelopment())
{
    app.UseSwaggerUI(c =>
    {
        c.SwaggerEndpoint("/swagger/v1/swagger.json", "My API V1");
    });
}

/// <summary>
/// Hàm crop ảnh bằng SkiaSharp, trả về mảng byte.
/// </summary>
byte[] CropImageAsByteArray(string originalImagePath, float x1, float y1, float x2, float y2)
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

app.MapPost("/predict",
    async (PredictionEnginePool<AnceClassificationModel.ModelInput, AnceClassificationModel.ModelOutput> classificationPredictionEnginePool,
           PredictionEnginePool<DetectAnceModel.ModelInput, DetectAnceModel.ModelOutput> detectionPredictionEnginePool,
           HttpRequest request) =>
    {
        // Lấy ảnh từ request
        var imageFile = request.Form.Files[0];

        // Tạo folder lưu ảnh nếu chưa tồn tại
        var imagesFolder = Path.Combine(Directory.GetCurrentDirectory(), "datasets");
        if (!Directory.Exists(imagesFolder))
        {
            Directory.CreateDirectory(imagesFolder);
        }

        // Tạo tên file gốc
        var random = new Random();
        var timestamp = DateTime.Now.ToString("yyMMddhhmmss");
        var uniqueFileName = $"{timestamp}_{random.Next()}_{imageFile.FileName}";
        var filePath = Path.Combine(imagesFolder, uniqueFileName);

        // Lưu ảnh gốc
        using (var fileStream = new FileStream(filePath, FileMode.Create))
        {
            await imageFile.CopyToAsync(fileStream);
        }

        // Chuẩn bị input cho mô hình detectBox
        var inputDetectBox = new DetectAnceModel.ModelInput
        {
            Image = MLImage.CreateFromFile(filePath),
        };

        // Gọi model detection
        var detectBoxData = await Task.FromResult(detectionPredictionEnginePool.Predict(inputDetectBox));

        // Lấy bounding boxes
        float[] bboxes = detectBoxData.PredictedBoundingBoxes ?? new float[0];

        // Ta dùng cấu trúc "label -> (sum, count)"
        var labelSumScores = new Dictionary<string, (float sum, int count)>();

        // Duyệt qua tất cả box
        for (int i = 0; i < bboxes.Length; i += 4)
        {
            float x1 = bboxes[i];
            float y1 = bboxes[i + 1];
            float x2 = bboxes[i + 2];
            float y2 = bboxes[i + 3];

            // Crop ảnh
            var croppedImageBytes = CropImageAsByteArray(filePath, x1, y1, x2, y2);

            // Lưu từng ảnh crop vào folder datasets (nếu muốn)
            //var croppedFileName = $"{timestamp}_{random.Next()}_crop_{i}.png";
            //var croppedPath = Path.Combine(imagesFolder, croppedFileName);
            //await File.WriteAllBytesAsync(croppedPath, croppedImageBytes);

            // Gọi model classification
            var inputDetectLabel = new AnceClassificationModel.ModelInput
            {
                ImageSource = croppedImageBytes,
            };
            var detectLabelData = await Task.FromResult(classificationPredictionEnginePool.Predict(inputDetectLabel));

            // Lấy list key-value
            var sortedScores = AnceClassificationModel.GetSortedScoresWithLabels(detectLabelData)
                                  // Lọc bớt "N_LoChanLong" nếu cần
                                  .Where(p => p.Key != "N_LoChanLong")
                                  .ToList();

            // Cộng dồn score
            foreach (var kv in sortedScores)
            {
                if (!labelSumScores.ContainsKey(kv.Key))
                {
                    labelSumScores[kv.Key] = (kv.Value, 1); // sum=kv.Value, count=1
                }
                else
                {
                    var (oldSum, oldCount) = labelSumScores[kv.Key];
                    labelSumScores[kv.Key] = (oldSum + kv.Value, oldCount + 1);
                }
            }
        }

        // Sau khi duyệt qua tất cả box, tính trung bình = sum / count cho mỗi label
        var labelAvgScores = labelSumScores
            .ToDictionary(
                x => x.Key,
                x => x.Value.sum / x.Value.count
            );

        // Tìm label có trung bình cao nhất
        var maxLabel = labelAvgScores
                       .OrderByDescending(x => x.Value)
                       .FirstOrDefault();

        // "predictedLabel" = nhãn có average score cao nhất
        string bestLabel = maxLabel.Key ?? "";
        float bestAvg = maxLabel.Value;

        // Chuẩn bị probability (key-value) sắp xếp giảm dần
        var sortedFinalProb = labelAvgScores
            .OrderByDescending(kv => kv.Value)
            .Select(kv => new { key = kv.Key, value = kv.Value })
            .ToList();

        // Tạo object detectLabel duy nhất
        var finalDetectLabel = new
        {
            predictedLabel = bestLabel,
            probability = sortedFinalProb
        };

        // Trả về JSON
        var response = new
        {
            detectBox = new
            {
                Score = detectBoxData.Score,
                PredictedBoundingBoxes = detectBoxData.PredictedBoundingBoxes
            },
            detectLabel = finalDetectLabel
        };

        return Results.Json(response);
    });


// Endpoint nhận request xử lý ảnh
app.MapPost("/detectAcne", async (HttpRequest request, PredictionQueueService queueService) =>
{
    // Kiểm tra API Key
    if (!request.Headers.TryGetValue("Authorization", out var authHeader) || authHeader != "Apikey detectAcneRandomFace2001VNZ")
    {
        return Results.Unauthorized();
    }

    // Kiểm tra file ảnh
    var imageFile = request.Form.Files.FirstOrDefault();
    if (imageFile == null)
    {
        return Results.BadRequest(new { message = "Không tìm thấy file ảnh trong request." });
    }

    var predictionRequest = new PredictionRequest
    {
        Image = imageFile,
        RequestId = $"{DateTime.Now:yyMMddHHmmss}-{Guid.NewGuid()}",
        CompletionSource = new TaskCompletionSource<object>()
    };

    // Nếu server quá tải, trả về lỗi 503 ngay lập tức
    if (!await queueService.EnqueueRequest(predictionRequest))
    {
        return Results.StatusCode(503); // Service Unavailable
    }

    // Chờ tối đa 60s, nếu timeout thì trả về 408 (Request Timeout)
    var timeoutTask = Task.Delay(TimeSpan.FromSeconds(60));
    var completedTask = await Task.WhenAny(predictionRequest.CompletionSource.Task, timeoutTask);

    if (completedTask == timeoutTask)
    {
        return Results.StatusCode(408); // Request Timeout
    }

    return Results.Json(await predictionRequest.CompletionSource.Task);
});

app.Run();