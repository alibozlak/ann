package dev.bozlak.ann;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface ANN extends Function<INDArray, INDArray> {

    Layer[] getLayers();
    
    int getLayerCount();

    /** 
     * @param learningRate float 
     * @param trainingStepCount int
     * @param lossFunction dev.bozlak.ann.LossFunction
     * @param featureMatrix INDArray - Should be <b>(feature_count x sample_size) dimension matrix (2D tensor).</b>
     * @param labelRowMatrix INDArry - Should be <b>(1 x sample_size) dimension matrix (2D tensor)</b>
     * @return trained ANN
     */
    ANN trainWithFullDatasetBatch(
        float learningRate, 
        int trainingStepCount, 
        INDArray featureMatrix, 
        INDArray labelRowMatrix,
        LossFunction lossFunction
    );

    /**    
     * <b>m = dataset_sample_size</b><br>
     * <b>n_0 = feature_count</b>
     * @param datasetFeatureMatrix2dTensor <b>(n_0 x m) dim matrix (2D tensor)</b>
     * @return <b>(m x n_last x 1) dim 3D tensor. (For example, For sigmoid, ReLU, Linear -> n_last = 1. (m x 1 x 1) tensor)</b>
     */
    INDArray applyResult3dTensor(INDArray datasetFeatureMatrix2dTensor);
}
