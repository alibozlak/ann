package dev.bozlak.ann.loss_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class BinaryCrossEntropyImpl implements BinaryCrossEntropy {

    private static BinaryCrossEntropy binaryCrossEntropy;

    private BinaryCrossEntropyImpl(){}

    public static final BinaryCrossEntropy getInstance(){
        if (binaryCrossEntropy == null)
            binaryCrossEntropy = new BinaryCrossEntropyImpl();
        return binaryCrossEntropy;
    }

    @Override
    public INDArray calculteLoss(INDArray nnPredicitonTensor, INDArray labelTensor) {
        INDArray oneMinusPredictionTensor = nnPredicitonTensor.mul(-1).addi(1);
        INDArray new_nnPredictionTensor = Transforms.log(nnPredicitonTensor, true);     // <---- ln(0) ?
        Transforms.log(oneMinusPredictionTensor, false);                                // <---- ln(0) ?

        new_nnPredictionTensor.muli(labelTensor);
        INDArray oneMinusLabelTensor = labelTensor.mul(-1).addi(1);     
        oneMinusPredictionTensor.muli(oneMinusLabelTensor);
        
        oneMinusPredictionTensor.addi(new_nnPredictionTensor);
        return oneMinusPredictionTensor.muli(-1);
    }

    /**
     * 
     * @param nnPredicitonTensor <b>(m x 1 x 1) dim tensor.</b>
     * @param labelTensor <b>(m x 1 x 1) dim tensor.</b>
     * @return <b>(m x 1 x 1) dim tensor.</b>
     */
    @Override
    public INDArray dLoss_dzLast(INDArray nnPredictionTensor, INDArray labelTensor) {
        return nnPredictionTensor.sub(labelTensor);     // <--- Copy. Not in-place.
    }

    @Override
    public INDArray dLoss_dyHat(INDArray nnPredictionTensor, INDArray labelTensor) {
        // Not implemented. Because this method can possible NaN. 
        // zLast > 17 => yHat = 1. (Float precision problem.)
        // DLoss(yHat) = (yHat - y)/(yHat*(1-yHat)).  <----- yHat should not 0 or 1. 
        throw new UnsupportedOperationException("Not supported yet.");

        // Recommended : 
        // this.dLoss_dzLast(INDArray nnPredictionTensor, INDArray labelTensor) method. 
    }
}
