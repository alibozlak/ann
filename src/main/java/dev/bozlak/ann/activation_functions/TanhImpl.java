package dev.bozlak.ann.activation_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class TanhImpl implements Tanh {

    private static final Tanh INSTANCE = new TanhImpl();

    private TanhImpl() {
    }

    public static final Tanh getInstance() {
        return INSTANCE;
    }

    @Override
    public INDArray dg_dz(INDArray zCoolumnMatrix) {
        INDArray tanhOutputMatrix = this.apply(zCoolumnMatrix);
        return this.dLayerOutput_dz_with_outputMatrix(tanhOutputMatrix);
    }

    @Override
    public String getName() {
        return "Tanh";
    }

    @Override
    public INDArray apply(INDArray zMatrix) {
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
    public INDArray dLayerOutput_dz_with_outputMatrix(INDArray layerOutputMatrix) {
        INDArray tanhOutputSquareMatrix = Transforms.pow(layerOutputMatrix, 2, true);
        tanhOutputSquareMatrix.muli(-1).addi(1);

        return tanhOutputSquareMatrix;
    }

    @Override
    public ActivationFunction getEnumActivationFunction() {
        return ActivationFunction.TANH;
    }
}
