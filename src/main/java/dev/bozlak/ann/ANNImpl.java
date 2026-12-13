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
        long m = datasetFeatureTensor.size(0);
        long n0 = datasetFeatureTensor.size(1);
        INDArray predictionMatrix2dTensor = datasetFeatureTensor.reshape(m, n0).transpose();

        for (int i = 0; i < this.layerCount; i++)
            predictionMatrix2dTensor = this.layers[i].applyWith2DTensor(predictionMatrix2dTensor);

        long nLast = predictionMatrix2dTensor.size(0);
        return predictionMatrix2dTensor.transpose().dup('c').reshape(m, nLast, 1);
    }
}
