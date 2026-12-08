package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class ANNImpl implements ANN {

    private Layer[] layers;

    @Override
    public INDArray apply(INDArray featureMatrix) {
        int layerCount = this.layers.length;
        INDArray predictMatrix = this.layers[0].apply(featureMatrix);

        for (int i = 1; i < layerCount; i++)
            predictMatrix = this.layers[i].apply(predictMatrix);
        return predictMatrix;
    }

    @Override
    public Layer[] getLayers() {
        return this.layers;
    }

    @Override
    public int getLayerCount() {
        return this.layers.length;
    }
}
