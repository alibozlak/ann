package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class CostFunction {
    
    public static final float calculateCost(INDArray losses) {
        return losses.meanNumber().floatValue();
    }
}
