package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface CanDerivativeWithOutputMatrix {
    
    INDArray dLayerOutput_dz_with_outputMatrix(INDArray layerOutputMatrix);
}
