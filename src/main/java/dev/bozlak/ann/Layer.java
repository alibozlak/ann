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
     * m = sample_count <br>
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * 
     * @param aInputMatrix Should be <b>(n_{i-1} x m) dim matrix (2D tensor)</b>
     * @return <b>(n_i x m) dim matrix (2D tensor) </b>
     */
    INDArray getZmatrix2dTensor(INDArray aInputMatrix);

    /**
     * m = sample_count <br>
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * 
     * @param aInputMatrix Should be <b>(n_{i-1} x m) dim matrix (2D tensor)</b>
     * @return <b>(n_i x m) dim matrix (2D tensor) </b>
     */
    INDArray applyWith2DTensor(INDArray aInputMatrix);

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
     * m = sample_count <br>
     * n_i = neuron_count <br>
     * 
     * @param zMatrix Should be <b>(n_i x m) dim matrix (2D tensor)</b>
     * @return <b>(1 x n_i x 1)[] </b> dim 3D tensor's array. array.length = m. 
     */
    INDArray[] getZ_3dTensor(INDArray zMatrix);

    /**
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param layerInputTensor Should be <b>(1 x n_{i-1} x 1) tensor</b>
     * @return <b>(1 x 1 x n_{i-1} dimension tensor)</b>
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
