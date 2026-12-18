package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class ReLUFunctionImpl implements ReLUFunction {

    private static ReLUFunction INSTANCE;

    private ReLUFunctionImpl(){}

    public static ReLUFunction getInstance(){
        if (INSTANCE == null)
            INSTANCE = new ReLUFunctionImpl();
        return INSTANCE;
    }

    /**
     * n_i = layer_neuron_count <br>
     * 
     * @param zTensor Should <b>(1 x n_i x 1) dim tensor</b>. 
     * @return <b>(1 x n_i x 1) dim tensor. COPY (NOT IN-PLACE) operation.</b>
     */
    @Override
    public INDArray dg_dz(INDArray zTensor) {
        return zTensor.gte(0.0f).castTo(zTensor.dataType());
    }

    @Override
    public String getName() {
        return "ReLU";
    }

    @Override
    public INDArray apply(INDArray zTensor) {
        return Transforms.max(zTensor, 0.0, true);
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.RELU;
    }

    @Override
    public INDArray applyWith2DTensor(INDArray zMatrix) {
        return Transforms.max(zMatrix, 0.0, true);
    }
    
}
