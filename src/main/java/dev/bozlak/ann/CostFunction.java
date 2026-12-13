package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class CostFunction {
    
    /**
     * @param lossTensor <b>(m x n_last x 1 dim) tensor. 
     *      (For example : binary classification, linear or ReLU -> (m x 1 x 1). Because, n_last = 1.)</b>
     * @return <b>Scalar J</b>
     */
    public static final float calculateCost(INDArray lossTensor) {
        return lossTensor.meanNumber().floatValue();
    }
}
