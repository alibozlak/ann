package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class LeakyReLUImpl implements LeakyReLU {

    private float epsilon;

    public LeakyReLUImpl(float smallEpsilonPositiveNumber){
        this.validateEpsilon(smallEpsilonPositiveNumber);
        this.epsilon = smallEpsilonPositiveNumber;
    }

    private void validateEpsilon(float epsilon){
        if (epsilon <= 0)
            throw new RuntimeException("Epsilon should be greater than 0 !!");
        if (epsilon >= 1)
            throw new RuntimeException("Epsilon should be less than 1 !!"); 
    }

    /**
     * n_i = layer_neuron_count <br>
     * 
     * @param zTensor Should <b>(1 x n_i x 1) dim tensor</b>. 
     * @return <b>(1 x n_i x 1) dim tensor. COPY (NOT IN-PLACE) operation.</b>
     */
    @Override
    public INDArray dg_dz(INDArray zTensor) {
        INDArray relu_dg_dz = zTensor.gte(0.0f).castTo(zTensor.dataType());
        relu_dg_dz.muli(1.0f - this.epsilon).addi(this.epsilon);

        return relu_dg_dz;
    }

    @Override
    public String getName() {
        return "Leaky ReLU";
    }

    /**  
     * @param zTensor (m x n_i x 1) dim tensor
     * @return (m x n_i x 1) dim tensor
     */
    @Override
    public INDArray apply(INDArray zTensor) {
        INDArray leakyTensor = zTensor.mul(this.epsilon);
        Transforms.max(leakyTensor, zTensor, false);

        return leakyTensor;
    }

    @Override
    public float getLeakyEpsilon() {
        return this.epsilon;
    }

    @Override
    public void updateLeakyEpsilon(float newEpsilon) {
        this.validateEpsilon(newEpsilon);
        this.epsilon = newEpsilon;
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.LEAKY_RELU;
    }

    @Override
    public INDArray applyWith2DTensor(INDArray zMatrix) {
        INDArray leakyTensor = zMatrix.mul(this.epsilon);
        Transforms.max(leakyTensor, zMatrix, false);

        return leakyTensor;
    }
}
