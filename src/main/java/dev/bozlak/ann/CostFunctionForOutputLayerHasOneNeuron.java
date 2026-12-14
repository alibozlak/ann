package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class CostFunctionForOutputLayerHasOneNeuron {
    
    /**
     * @param lossTensor <b>(m x 1 x 1 dim) tensor. 
     *      (For example : sigmoid, linear or ReLU activation functions)</b>
     * @return <b>J</b>
     */
    public static final float calculateCost(INDArray lossTensor) {
        return lossTensor.meanNumber().floatValue();
    }
}
