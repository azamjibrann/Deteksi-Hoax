using System;
using Microsoft.ML;
using Microsoft.ML.Data;
using System.IO;


public class HoaxData
{
    // Indeks kolom di file CSV: topik=0, keyword=1, tweet=2, gambar=3, url=4, label=5
    [LoadColumn(2)]
    public string Tweet = string.Empty; 

    [LoadColumn(5)]
    public string Label = string.Empty; 
}

// Kelas output prediksi
public class HoaxPrediction
{
    
    [ColumnName("PredictedLabel")]
    public string PredictedLabel = string.Empty; 
}

public class Program
{
    // Lokasi file dataset dan model
    private static readonly string DATA_FILE_PATH = "hoax.csv"; 
    private static readonly string MODEL_FILE_PATH = "HoaxClassificationModel.zip";

    public static void Main(string[] args)
    {
        // 1. Inisialisasi ML Context
        var mlContext = new MLContext(seed: 0);

        if (!File.Exists(DATA_FILE_PATH))
        {
            Console.WriteLine($"Error: File '{DATA_FILE_PATH}' tidak ditemukan.");
            return;
        }

        // 2. Memuat Data
        IDataView dataView = mlContext.Data.LoadFromTextFile<HoaxData>(
            DATA_FILE_PATH, 
            separatorChar: ',', 
            hasHeader: true
        );

        // 3. Membagi Data (80% Training, 20% Testing)
        var trainTestData = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2, seed: 0);

        // 4. Membuat Pipeline Data dan Pelatihan
        var dataProcessPipeline = mlContext.Transforms.Conversion.MapValueToKey(outputColumnName: "LabelKey", inputColumnName: "Label")
            .Append(mlContext.Transforms.Text.FeaturizeText(outputColumnName: "Features", inputColumnName: "Tweet"))
            .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(
                labelColumnName: "LabelKey", 
                featureColumnName: "Features"
            ));

        var trainingPipeline = dataProcessPipeline
            .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel", "PredictedLabel"));

        Console.WriteLine("=================== Mulai Pelatihan Model ===================");

        // 5. Melatih Model
        var trainedModel = trainingPipeline.Fit(trainTestData.TrainSet);

        Console.WriteLine("=================== Pelatihan Selesai ===================");

        // 6. Mengevaluasi Model
        var predictions = trainedModel.Transform(trainTestData.TestSet);
        var metrics = mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "LabelKey");

        Console.WriteLine($"\n=================== Hasil Evaluasi Model ===================");
        Console.WriteLine($"* Akurasi Model (Micro Accuracy): {metrics.MicroAccuracy:P4}"); 
        // METRIK MAKRO 
        Console.WriteLine($"* Macro Accuracy: {metrics.MacroAccuracy:P4}");
        
        Console.WriteLine($"* Log Loss: {metrics.LogLoss:P4}");
        Console.WriteLine("============================================================\n");


        // 7. Menyimpan Model
        mlContext.Model.Save(trainedModel, trainTestData.TrainSet.Schema, MODEL_FILE_PATH);
        Console.WriteLine($"Model telah disimpan ke: {MODEL_FILE_PATH}");

        // 8. Contoh Prediksi
        var predEngine = mlContext.Model.CreatePredictionEngine<HoaxData, HoaxPrediction>(trainedModel);

        var sampleHoax = new HoaxData { Tweet = "BERITA VIRAL! Makan bawang putih mentah tiap hari bisa sembuhkan segala jenis penyakit dalam 24 jam." };
        var sampleValid = new HoaxData { Tweet = "Presiden Jokowi meresmikan proyek infrastruktur tol Trans Jawa di akhir masa jabatannya." };

        var predHoax = predEngine.Predict(sampleHoax);
        var predValid = predEngine.Predict(sampleValid);

        Console.WriteLine($"\n=================== Contoh Prediksi ===================");
        Console.WriteLine($"[Hoax Test]: '{sampleHoax.Tweet}'");
        Console.WriteLine($"Prediksi: {predHoax.PredictedLabel.ToUpper()}");

        Console.WriteLine($"\n[Valid Test]: '{sampleValid.Tweet}'");
        Console.WriteLine($"Prediksi: {predValid.PredictedLabel.ToUpper()}");
        Console.WriteLine("=======================================================");
    }
}