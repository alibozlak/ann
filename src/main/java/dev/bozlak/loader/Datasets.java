package dev.bozlak.loader;

import org.nd4j.linalg.api.ndarray.INDArray;

public class Datasets {
    
    public final INDArray TRAIN_DATASET_FEATURE_MATRIX;
    public final INDArray TRAIN_DATASET_LABEL_MATRIX;
    
    public final INDArray TEST_DATASET_FEATURE_MATRIX;
    public final INDArray TEST_DATASET_LABEL_MATRIX;

    public Datasets(
        INDArray trainDatasetFeatureMatrix, 
        INDArray trainDatasetLabelMatrix, 
        INDArray testDatasetFeatureMatrix, 
        INDArray testDatasetLabelMatrix) {

        this.TRAIN_DATASET_FEATURE_MATRIX = trainDatasetFeatureMatrix.transpose();
        this.TRAIN_DATASET_LABEL_MATRIX = trainDatasetLabelMatrix.transpose();
        this.TEST_DATASET_FEATURE_MATRIX = testDatasetFeatureMatrix.transpose();
        this.TEST_DATASET_LABEL_MATRIX = testDatasetLabelMatrix.transpose();        
    }
    
}

