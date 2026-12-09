package dev.bozlak.ann;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface ActivationFunction extends Function<INDArray, INDArray> {

    String getName();

    dev.bozlak.ann.activation_functions.ActivationFunction getEnumActivationFunction();

    /**
     * n_i = layer_neuron_count <br>
     * @param zColumnMatrix Should <b>single sample (n_i x 1)</b> column matrix 
     * @return <b>(n_i x 1)</b> column matrix. <b>COPY (NOT IN-PLACE) operation.</b>
     */
    INDArray dg_dz(INDArray zColumnMatrix);

    // /**
    //  * n_i = layer_neuron_count <br>
    //  * @param zColumnMatrix Should <b>single sample (n_i x 1)</b> column matrix 
    //  * @return <b>(n_i x 1)</b> column matrix. <b>IN-PLACE operation.</b>
    //  */
    // INDArray vectorized_dg_dz_inplace(INDArray zColumnMatrix);

    
}
