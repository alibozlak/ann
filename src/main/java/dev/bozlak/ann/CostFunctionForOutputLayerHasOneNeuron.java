package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class CostFunctionForOutputLayerHasOneNeuron {
    
    /**
     * @param lossTensor <b>(m x 1 x 1 dim) tensor. 
     *      (For example : sigmoid, linear or ReLU activation functions)</b>
     * @return <b>J : 0 dimension ((1,1,1)-scalar) tensor</b>
     */
    public static final INDArray calculateCost(INDArray lossTensor) {
        return lossTensor.mean(1, 1, 1);
    }
}
