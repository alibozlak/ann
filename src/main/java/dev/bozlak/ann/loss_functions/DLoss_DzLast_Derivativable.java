package dev.bozlak.ann.loss_functions;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface DLoss_DzLast_Derivativable {

    /**
     * 
     * @param nnPredicitonTensor <b>(m x 1 x 1) dim tensor.</b>
     * @param labelTensor <b>(m x 1 x 1) dim tensor.</b>
     * @return <b>(m x 1 x 1) dim tensor.</b>
     */
    INDArray dLoss_dzLast(INDArray nnPredictionTensor, INDArray labelTensor);
}