package dev.bozlak.loader;

import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.List;

import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;

import com.opencsv.CSVReader;

public class DataSetLoaderFromCsvFile implements DataSetLoader {

    private static final DataSetLoaderFromCsvFile INSTANCE = new DataSetLoaderFromCsvFile();

    private DataSetLoaderFromCsvFile(){}

    public static DataSetLoaderFromCsvFile getInstance(){
        return INSTANCE;
    }

    @Override
    public DataSet loadDataset(String csvFilePath) {
        InputStream inputStream = DataSetLoader.class.getClassLoader().getResourceAsStream(csvFilePath);
        if (inputStream == null)
            throw new RuntimeException(String.format("%s file not found!!", csvFilePath));

        try (CSVReader csvReader = new CSVReader(new InputStreamReader(inputStream, StandardCharsets.UTF_8));) {
            List<String[]> rows = csvReader.readAll();

            int sampleCount = rows.size() - 1;
            int featureCount = rows.get(0).length - 1; 

            float[][] features = new float[sampleCount][featureCount];
            float[][] labels = new float[sampleCount][1];

            for (int i = 1; i < rows.size(); i++) {
                String[] row = rows.get(i);
                for (int j = 0; j < featureCount; j++) {
                    features[i - 1][j] = Float.parseFloat(row[j].trim());
                }
                labels[i - 1][0] = Float.parseFloat(row[featureCount].trim());
            }

            return new DataSet(Nd4j.create(features), Nd4j.create(labels));
        } catch (Exception e) {
            throw new RuntimeException("Failed to load " + csvFilePath, e);
        }
    }
}
