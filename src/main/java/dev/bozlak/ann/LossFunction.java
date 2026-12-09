package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface LossFunction {

    INDArray calculteLoss(
        ANN neuralNetwork,
        INDArray datasetOrSingleSampleFeatureMatrix,
        INDArray labelsetOtSingleLableLabelMatrix
    );

    float dLoss_dNNPrediction(float nnPrediciton, float realLabel);

    INDArray dLoss_dyHat_matrix(INDArray nnPredictionMatrix, INDArray labelMatrix);
}
