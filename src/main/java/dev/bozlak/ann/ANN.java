package dev.bozlak.ann;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface ANN extends Function<INDArray, INDArray> {

    Layer[] getLayers();
    
    int getLayerCount();
}
