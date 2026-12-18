package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

public final class LayerImpl implements Layer {

    private INDArray weightTensor;
    private INDArray biasTensor;
    private ActivationFunction activationFunction;

    public LayerImpl(
        INDArray initialWeightTensor, 
        INDArray initialBiasTensor, 
        ActivationFunction activationFunction
    ) {
        this.updateWeightTensor(initialWeightTensor);
        this.updateBiasTensor(initialBiasTensor);
        this.updateActivationFunction(activationFunction);
    }

    /**
     * <b>m = sample_size </b><br>
     * <b>n_i = this_layer_neuron_count </b><br>
     * <b>n_{i-1} = previous_layer_neuron_count </b><br>
     * 
     * @param aInputTensor <b>(1 x n_{i-1} x 1) dim tensor.</b>
     * @return <b>(1 x n_i x 1) dim tensor.</b>
     */
    @Override
    public INDArray apply(INDArray aInputTensor) {
        INDArray zTensor = Nd4j.matmul(this.weightTensor, aInputTensor).addi(this.biasTensor);
        return this.activationFunction.apply(zTensor);
    }

    @Override
    public INDArray getWeightTensor() {
        return this.weightTensor;
    }

    @Override
    public INDArray getBiasTensor() {
        return this.biasTensor;
    }

    @Override
    public void updateWeightTensor(INDArray newWeightTensor) {
        // ToDO : Validations ..

        this.weightTensor = newWeightTensor;
    }

    @Override
    public void updateBiasTensor(INDArray newBiasTensor) {
        // ToDo : Validations ..

        this.biasTensor = newBiasTensor;
    }

    @Override
    public ActivationFunction getActivationFunction() {
        return this.activationFunction;
    }

    @Override
    public void updateActivationFunction(ActivationFunction newActivationFunction) {
        this.activationFunction = newActivationFunction;
    }

    @Override
    public INDArray[] getZ_3dTensor(INDArray zMatrix) {
        int neuronCount = zMatrix.rows();
        int sampleCount = zMatrix.columns();

        INDArray[] zTensors = new INDArray[sampleCount];
        for (int i = 0; i < sampleCount; i++) {
            zTensors[i] = zMatrix
                .getColumn(i)                        
                .dup('c')                            
                .reshape('c', 1, neuronCount, 1);    // (1 x n_i x 1)
        }
        return zTensors;

        // return zMatrix
        //     .transpose()                                 
        //     .dup('c')                                     
        //     .reshape('c', sampleCount, neuronCount, 1);
    }

    /**
     * n_{i-1} = previous_layer_neuron_count <br>
     * @param layerInputTensor Should be <b>(1 x n_{i-1} x 1) tensor</b>
     * @return <b>(1 x 1 x n_{i-1} dimension tensor)</b>
     */
    @Override
    public INDArray dZ_dW(INDArray layerInputTensor) {
        return layerInputTensor.permute(0, 2, 1);
    }

    @Override
    public INDArray dZ_dLayerInput() {
        return this.weightTensor;
    }

    @Override
    public INDArray applyWith2DTensor(INDArray aInputMatrix) {
        INDArray zMatrix = this.getZmatrix2dTensor(aInputMatrix);
        return this.activationFunction.applyWith2DTensor(zMatrix);
    }

    @Override 
    public INDArray getZmatrix2dTensor(INDArray aInputMatrix){
        INDArray weightMatrix2dTensor = this.weightTensor.slice(0).dup(); 
        INDArray biasMatrix2dTensor = this.biasTensor.slice(0).dup();
        return weightMatrix2dTensor.mmul(aInputMatrix).addi(biasMatrix2dTensor);
    }
}
