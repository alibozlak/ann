package dev.bozlak.ann;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface Layer extends Function<INDArray, INDArray> {
    
    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @return <b>(1 x n_i x n_{i-1}) dimension tensor</b>
     */
    INDArray getWeightTensor();

    /**
     * n_i = neuron_count <br>
     * @return <b>(1 x n_i x 1) dimension tensor</b>
     */
    INDArray getBiasTensor();

    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param newWeightTensor Should be <b>(1 x n_i x n_{i-1}) dimension tensor</b>
     */
    void updateWeightTensor(INDArray newWeightTensor);

    /**
     * n_i = neuron_count <br>
     * @param newBiasTensor Should be <b>(1 x n_i x 1) dimension tensor</b>
     */
    void updateBiasTensor(INDArray newBiasTensor);

    ActivationFunction getActivationFunction();
    void updateActivationFunction(ActivationFunction newActivationFunction);

    /**
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param layerInputTensor Should be <b>(m x n_{i-1} x 1) tensor</b>
     * @return <b>(m x 1 x n_{i-1} dimension tensor)
     */
    INDArray dZ_dW(INDArray layerInputTensor);

    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @return (1 x n_i x n_{i-1}) dimension <b>layer_weight_tensor</b>
     */
    INDArray dZ_dLayerInput();
    
    // /**
    //  * n_i = this_layer_neuron_count <br>
    //  * @param zTensor Should be <b>(m x n_i x 1) tensor</b>
    //  * @return <b>(m x n_i x 1) dim tensor.</b>
    //  */
    // INDArray dZ_dB(INDArray zTensor);

    // /**
    //  * n_i = neuron_count <br>
    //  * n_{i-1} = previous_layer_neuron_count <br>
    //  * @param layerInputTensor Should be <b>(m x n_{i-1} x 1) tensor</b>
    //  * @return <b>(m x n_i x n_{i-1} dimension tensor)
    //  */
    // INDArray dg_dLayerInput(INDArray layerInputTensor);

    // /**
    //  * n_i = neuron_count <br>
    //  * n_{i-1} = previous_layer_neuron_count <br>
    //  * @param layerInputTensor Should be <b>(m x n_{i-1} x 1) dim tensor</b>
    //  * @return <b>(1 x n_i x n_{i-1} dimension tensor)
    //  */
    // INDArray dg_dW(INDArray layerInputTensor);

    // /**
    //  * n_i = neuron_count <br>
    //  * n_{i-1} = previous_layer_neuron_count <br>
    //  * @param layerInputTensor Should be <b>(m x n_{i-1} x 1) tensor</b>
    //  * @return <b>(1 x n_i x 1 tensor)
    //  */
    // INDArray dg_dB(INDArray layerInputTensor);
}
