package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface LossFunction {

    /**
     * m = sample_count <br>
     * 
     * @param nnPredicitonTensor <b>(m x 1 x 1) dim tensor.</b>
     * @param labelTensor <b>(m x 1 x 1) dim tensor.</b>
     * @return <b>(m x 1 x 1) dim tensor.</b>
     */
    INDArray calculteLoss(
        INDArray nnPredicitonTensor,
        INDArray labelTensor
    );

    /**
     * 
     * @param nnPredicitonTensor <b>(1 x 1 x 1) dim tensor.</b>
     * @param labelTensor <b>(1 x 1 x 1) dim tensor.</b>
     * @return <b>(1 x 1 x 1) dim tensor.</b>
     */
    INDArray dLoss_dyHat(INDArray nnPredictionTensor, INDArray labelTensor);
}
