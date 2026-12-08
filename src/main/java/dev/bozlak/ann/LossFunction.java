package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface LossFunction {

    INDArray calculteLoss(INDArray datasetOrSingleSample);

    float dLoss_dNNPrediction(float nnPrediciton);
}
