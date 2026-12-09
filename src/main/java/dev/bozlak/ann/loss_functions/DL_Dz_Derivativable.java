package dev.bozlak.ann.loss_functions;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface DL_Dz_Derivativable {

    INDArray dL_dz(INDArray nnPredictionMatrix, INDArray labelMatrix);
}