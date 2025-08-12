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

// Endpoint để ping đánh thức server và reload lại model nếu cần
app.MapPost("/wakeUp", async (HttpRequest request, PredictionQueueService queueService) =>
{
    // Kiểm tra API Key
    if (!request.Headers.TryGetValue("Authorization", out var authHeader) || authHeader != "Apikey detectAcneRandomFace2001VNZ")
    {
        return Results.Unauthorized();
    }
    await queueService.WakeUpAsync();
    return Results.Ok(new { message = "Wake up thành công!" });
});

app.Run();