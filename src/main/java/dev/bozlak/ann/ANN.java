package dev.bozlak.ann;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface ANN extends Function<INDArray, INDArray> {

    Layer[] getLayers();
    
    int getLayerCount();

    // /** 
    //  * @param learningRate
    //  * @param trainingStepCount
    //  * @param featureMatrix Should be <b>(sample_size x feature_count x 1) dimension tensor</b>
    //  * @param labelColumnMatrix Should be <b>(sample_size x 1 x 1) dimension tensor</b>
    //  */
    // ANN trainWithFullDatasetBatch(
    //     float learningRate, 
    //     int trainingStepCount, 
    //     INDArray featureMatrix, 
    //     INDArray labelColumnMatrix,
    //     LossFunction lossFunction
    // );
}
