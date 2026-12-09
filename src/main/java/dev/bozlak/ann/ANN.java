package dev.bozlak.ann;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface ANN extends Function<INDArray, INDArray> {

    Layer[] getLayers();
    
    int getLayerCount();

    /**
     * 
     * @param learningRate
     * @param trainingStepCount
     * @param featureMatrix Should be <b>(feature_count x sample_size) dimension matrix</b>
     * @param labelColumnMatrix Should be <b>(sample_size x 1) dimension matrix</b>
     */
    void train(
        float learningRate, 
        int trainingStepCount, 
        INDArray featureMatrix, 
        INDArray labelColumnMatrix,
        LossFunction lossFunction
    );
}
