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
     * @param datasetFeatureMatrix2dTensor <b>(n_0 x m) dim matrix (2D tensor)</b>
     * @return <b>(n_last x m) dim matrix (2D tensor). (For example, For sigmoid, ReLU, Linear -> n_last = 1. (1 x m) matrix)</b>
     */
    @Override
    public INDArray apply(INDArray datasetFeatureMatrix2dTensor) {
        INDArray predictionMatrix2dTensor = datasetFeatureMatrix2dTensor;

        for (int i = 0; i < this.layerCount; i++)
            predictionMatrix2dTensor = this.layers[i].applyWith2DTensor(predictionMatrix2dTensor);

        return predictionMatrix2dTensor;
        // long nLast = predictionMatrix2dTensor.size(0);
        // long m = predictionMatrix2dTensor.size(1);
        // return predictionMatrix2dTensor.transpose().dup('c').reshape(m, nLast, 1);
    }
}
