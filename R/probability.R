# Unit-fraction primitives corresponding to floorDecon.probability.
rank_cutoff <- function(values, alpha=0.05){
 if(!is.numeric(values)||length(values)==0||any(!is.finite(values))||alpha<=0||alpha>=1)stop("invalid input")
 k<-ceiling((length(values)+1)*(1-alpha))
 if(k>length(values))return(Inf)
 sort(values)[k]
}
sustained_probability_boundary <- function(level, probability, power=.9){
 if(length(level)!=length(probability)||length(level)==0||any(!is.finite(level))||any(!is.finite(probability))||
 any(diff(level)<=0)||any(level<0|level>1)||any(probability<0|probability>1)||power<=0||power>=1)stop("invalid input")
 for(i in seq_along(level))if(level[i]>0&&all(probability[i:length(level)]>=power))return(level[i])
 NA_real_
}
few_point_boundary <- function(tau, mean0, low_sd, slope, power=.9){
 if(power<=0||power>=1)stop("invalid power")
 if(any(!is.finite(c(tau,mean0,low_sd,slope)))||slope<=0||low_sd<0)return(NA_real_)
 max(0,(tau-mean0+qnorm(power)*low_sd)/slope)
}
stopifnot(is.infinite(rank_cutoff(c(0,.1))),rank_cutoff(0:18)==18,
 sustained_probability_boundary(c(0,.01,.02,.03),c(0,.95,.8,.95))==.03,
 is.na(sustained_probability_boundary(c(0,.01,.02),c(0,.95,.6))),
 abs(few_point_boundary(.02,.01,.005,1)-(.01+qnorm(.9)*.005))<1e-12)
