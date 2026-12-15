package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class TanhImpl implements Tanh {

    private static Tanh INSTANCE;

    private TanhImpl() {
    }

    public static final Tanh getInstance() {
        if (INSTANCE == null)
            INSTANCE = new TanhImpl();
        return INSTANCE;
    }

    @Override
    public INDArray dg_dz(INDArray zTensor) {
        INDArray tanhOutputTensor = this.apply(zTensor);
        return this.dLayerOutput_dz(tanhOutputTensor);
    }

    @Override
    public String getName() {
        return "Tanh";
    }

    @Override
    public INDArray applyWith2DTensor(INDArray zMatrix) {
        INDArray upE = zMatrix.mul(2); 
        Transforms.exp(upE, false); 
        upE.addi(-1); 

        INDArray downE = zMatrix.mul(2);
        Transforms.exp(downE, false);
        downE.addi(1);

        upE.divi(downE);
        return upE;
    }

    @Override
    public INDArray apply(INDArray zTensor) {
        INDArray upE = zTensor.mul(2); 
        Transforms.exp(upE, false); 
        upE.addi(-1); 

        INDArray downE = zTensor.mul(2);
        Transforms.exp(downE, false);
        downE.addi(1);

        upE.divi(downE);
        return upE;
    }

    public INDArray dLayerOutput_dz(INDArray layerOutputTensor) {
        INDArray tanhOutputSquareTensor = Transforms.pow(layerOutputTensor, 2, true);
        tanhOutputSquareTensor.muli(-1).addi(1);

        return tanhOutputSquareTensor;
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.TANH;
    }
}
