package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class ANNImpl implements ANN {

    private final Layer[] layers;
    private final int layerCount;

    public ANNImpl(Layer... layers){
        this.layers = layers;
        this.layerCount = layers.length;
    }

    @Override
    public Layer[] getLayers() {
        return this.layers;
    }

    @Override
    public int getLayerCount() {
        return this.layerCount;
    }

    /**    
     * <b>m = dataset_sample_size</b><br>
     * <b>n_0 = feature_count</b>
     * @param datasetFeatureTensor <b>(m x n_0 x 1) dim tensor</b>
     * @return <b>(m x n_last x 1) dim tensor. (For example, For sigmoid, ReLU, Linear -> n_last = 1. (m x 1 x 1) dim tensor)</b>
     */
    @Override
    public INDArray apply(INDArray datasetFeatureTensor) {
        INDArray predictionTensor = this.layers[0].apply(datasetFeatureTensor);
        for (int i = 1; i < this.layerCount; i++)
            predictionTensor = this.layers[i].apply(predictionTensor);
        return predictionTensor;
    }
}
