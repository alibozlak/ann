package dev.bozlak.ann.loss_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public final class HalfSquaredErrorImpl implements HalfSquaredError {

    private static HalfSquaredErrorImpl INSTANCE;

    private HalfSquaredErrorImpl(){}

    public static final HalfSquaredErrorImpl getInstance(){
        if (INSTANCE == null)
            INSTANCE = new HalfSquaredErrorImpl();
        return INSTANCE;
    }

    /**
     * m = sample_count <br>
     * 
     * @param nnPredicitonTensor <b>(m x 1 x 1) dim tensor.</b>
     * @param labelTensor <b>(m x 1 x 1) dim tensor.</b>
     * @return <b>(m x 1 x 1) dim tensor.</b>
     */
    @Override
    public INDArray calculteLoss(INDArray nnPredicitonTensor, INDArray labelTensor) {
        INDArray labelTensorMinusPredictionTensor = nnPredicitonTensor.mul(-1.0f).addi(labelTensor);
        Transforms.pow(labelTensorMinusPredictionTensor, 2, false);  // <--- dup : false. IN-PLACE operation.
        return labelTensorMinusPredictionTensor.divi(2.0f);
    }

    /**
     * 
     * @param nnPredicitonTensor <b>(1 x 1 x 1) dim tensor.</b>
     * @param labelTensor <b>(1 x 1 x 1) dim tensor.</b>
     * @return <b>(1 x 1 x 1) dim tensor.</b>
     */
    @Override
    public INDArray dLoss_dyHat(INDArray nnPredictionTensor, INDArray labelTensor) {
        return nnPredictionTensor.sub(labelTensor);  // <--- Copy subtraction. Not in-place.
    }
}
