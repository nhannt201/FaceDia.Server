namespace API_DetectAnce
{
    public class PredictionRequest
    {
        public IFormFile Image { get; set; }
        public string RequestId { get; set; }
        public TaskCompletionSource<object> CompletionSource { get; set; }
    }

}
