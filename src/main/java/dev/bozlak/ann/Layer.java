package dev.bozlak.ann;

import java.util.function.Function;

import org.nd4j.linalg.api.ndarray.INDArray;

public interface Layer extends Function<INDArray, INDArray> {
    
    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @return <b>(n_i x n_{i-1}) dimension matrix</b>
     */
    INDArray getWeightMatrix();

    /**
     * n_i = neuron_count <br>
     * @return <b>(n_i x 1) dimension matrix</b>
     */
    INDArray getBiasMatrix();

    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param newWeightMatrix Should be <b>(n_i x n_{i-1}) dimension matrix</b>
     */
    void updateWeightMatrix(INDArray newWeightMatrix);

    /**
     * n_i = neuron_count <br>
     * @param newBiasMatrix Should be <b>(n_i x 1) dimension matrix</b>
     */
    void updateBiasMatrix(INDArray newBiasMatrix);

    ActivationFunction getActivationFunction();
    void updateActivationFunction(ActivationFunction newActivationFunction);

    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param layerInputColumnMatrix Should be <b>(n_{i-1} x 1) column matrix</b>
     * @return <b>(n_i x 1 column matrix)
     */
    INDArray dLayerOutput_dz_columnMatrix(INDArray layerInputColumnMatrix);

    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param layerInputColumnMatrix Should be <b>(n_{i-1} x 1) column matrix</b>
     * @return <b>(n_i x n_{i-1} dimension matrix)
     */
    INDArray dLayerOutputColumnMatrix_dLayerInputColumnMatrix(INDArray layerInputColumnMatrix);

    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param layerInputColumnMatrix Should be <b>(n_{i-1} x 1) column matrix</b>
     * @return <b>(n_i x n_{i-1} dimension matrix)
     */
    INDArray dLayerOutputColumnMatrix_dW_matrix(INDArray layerInputColumnMatrix);

    /**
     * n_i = neuron_count <br>
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param layerInputColumnMatrix Should be <b>(n_{i-1} x 1) column matrix</b>
     * @return <b>(n_i x 1 column matrix)
     */
    INDArray dLayerOutputColumnMatrix_dB_matrix(INDArray layerInputColumnMatrix);
}
