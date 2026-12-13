package dev.bozlak.ann;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface ActivationFunction extends Function<INDArray, INDArray> {

    String getName();

    dev.bozlak.ann.activation_functions.ActivationFunction getEnumActivationFunction();

    /**
     * n_i = layer_neuron_count <br>
     * m = sample_count <br>
     * @param zTensor Should <b>(m x n_i x 1) dim tensor</b>. 
     * @return <b>(m x n_i x 1) dim tensor. COPY (NOT IN-PLACE) operation.</b>
     */
    INDArray dg_dz(INDArray zTensor);

    /**
     * m = sample_count <br>
     * n_i = layer_neuron_count <br>
     * @param zMatrix Should <b>(n_i x m) dim matrix (2D tensor)</b>. 
     * @return <b>(n_i x m) dim matrix (2D tensor) .</b>
     */
    INDArray applyWith2DTensor(INDArray zMatrix);
    
}
