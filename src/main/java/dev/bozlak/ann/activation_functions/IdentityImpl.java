package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

public class IdentityImpl implements IdentityFunction {

    private static IdentityImpl INSTANCE;

    private IdentityImpl(){}

    public static final IdentityImpl getInstance() {
        if (INSTANCE == null)
            INSTANCE = new IdentityImpl();
        return INSTANCE;
    }

    @Override
    public String getName() {
        return "Identity";
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.IDENTITY;
    }

    /**
     * n_i = layer_neuron_count <br>
     * 
     * @param zTensor Should <b>(1 x n_i x 1) dim tensor</b>. 
     * @return <b>(1 x n_i x 1) dim tensor. COPY (NOT IN-PLACE) operation.</b>
     */
    @Override
    public INDArray dg_dz(INDArray zTensor) {
        return Nd4j.onesLike(zTensor);
    }

    @Override
    public INDArray apply(INDArray zTensor) {
        return zTensor;
    }

    @Override
    public INDArray applyWith2DTensor(INDArray zMatrix) {
        return zMatrix;
    }
}
