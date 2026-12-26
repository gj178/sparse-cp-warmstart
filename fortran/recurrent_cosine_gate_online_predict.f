      module online_predict
      use userinputs, only: maxnslip
      use utilities, only: jacobi
      implicit none
      integer, parameter :: nm=1,ce=1000,ci=8,nh=64,nin=30
      integer, save :: omode=0,gainmode=0,targetinc=120
      logical, save :: silent=.false.
      character(len=260), save :: logname='W:\results\predict_log.csv'
      real(8), parameter :: qgate=2.213826894760132d0,gaincut=-0.25d0
      real(8), save :: taugate=3.0d0
! Conservative defaults: use the full predicted increment only in the
! low-disagreement band identified by the gated validation experiment.
      real(8), save :: alpha=1.d0, stdcut=0.45d0, stdhigh=1.d99
      real(8), save :: wih(5760,nm),whh(12288,nm),bih(192,nm),bhh(192,nm),whead(384,nm),bhead(6,nm)
      real(8), save :: mps(6),sps(6),mle(6),sle(6),mdle(6),sdle(6),msd(12),ssd(12),mds(6),sds(6)
      real(8), save :: hcommit(nh,ce,ci,nm),htrial(nh,ce,ci,nm)
      real(8), save :: hzero(nh,nm)
      logical, save :: tvalid(ce,ci)=.false., taccept(ce,ci)=.false.
      logical, save :: hinit(ce,ci)=.false.
      logical, save :: lastdst_valid(ce,ci)=.false.
      real(8), save :: tstd(ce,ci),tpred(ce,ci,6),tgain(ce,ci)
      real(8), save :: lastdst(ce,ci,6),trialdst(ce,ci,6)
      real(8), save :: rmean(30),rscale(30),rcoef(30),rintercept
      real(8), save :: cached_dstran(6)=0
      integer, save :: lastkinc(ce,ci)=-1,iteracc(ce,ci)=0,curkinc=0,cur_el=1,cur_ip=1
      contains
      subroutine online_init()
      integer :: u,ios,i,j,h,m
      character(len=32) :: modeenv,envvalue
      character(len=260) :: assetdir
      real(8) :: tmpw(18822),tmpn(72),tmpg(91)
      real(8) :: rr(nh),zz(nh),nn(nh)
      assetdir='.';call get_environment_variable('CP_ASSET_DIR',assetdir,status=ios)
      hcommit=0.d0;htrial=0.d0
      call get_environment_variable('CP_PREDICT_MODE',modeenv,status=ios)
      if(ios==0) then
      if(trim(modeenv)=='record') then;omode=1
      elseif(trim(modeenv)=='hybrid') then;omode=2
      else;omode=0
      end if
      end if
      call get_environment_variable('CP_PREDICT_LOG',logname,status=ios)
      call get_environment_variable('CP_GAIN_MODE',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) gainmode
      call get_environment_variable('CP_GAIN_TARGET_INC',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) targetinc
      call get_environment_variable('CP_PREDICT_SILENT',envvalue,status=ios)
      if(ios==0) then;if(trim(envvalue)=='1') silent=.true.;end if
      call get_environment_variable('CP_PREDICT_ALPHA',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) alpha
      call get_environment_variable('CP_PREDICT_STD_MAX',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) stdcut
      call get_environment_variable('CP_PREDICT_TAU_MAX',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) taugate
      call get_environment_variable('CP_PREDICT_STD_HIGH',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) stdhigh
      if(omode==0) return
      do m=1,nm
      u=880+m
      open(u,file=trim(assetdir)//'\gru_model_'
     + //achar(48+m-1)//'.bin',access='stream',status='old',
     + action='read',iostat=ios)
      if(ios/=0) then;write(*,*) 'ONLINE_PRED open weight failed',m,ios;omode=0;return;end if
      read(u) tmpw;close(u)
      wih(:,m)=tmpw(1:5760);whh(:,m)=tmpw(5761:18048);bih(:,m)=tmpw(18049:18240)
      bhh(:,m)=tmpw(18241:18432);whead(:,m)=tmpw(18433:18816);bhead(:,m)=tmpw(18817:18822)
      end do
      open(879,file=trim(assetdir)//'\residual_normalizer.bin',
     + access='stream',status='old',action='read',iostat=ios)
      if(ios/=0) then;write(*,*) 'ONLINE_PRED open normalizer failed',ios;omode=0;return;end if
      read(879) tmpn;close(879)
      mps=tmpn(1:6);sps=tmpn(7:12);mle=tmpn(13:18);sle=tmpn(19:24);mdle=tmpn(25:30);sdle=tmpn(31:36)
      msd=tmpn(37:48);ssd=tmpn(49:60);mds=tmpn(61:66);sds=tmpn(67:72)
      if(gainmode==1) then
      open(878,file=trim(assetdir)//'\ridge_gain_parameters.bin',access='stream',status='old',action='read',iostat=ios)
      if(ios/=0) then;write(*,*) 'ONLINE_PRED open ridge failed',ios;omode=0;return;end if
      read(878) tmpg;close(878)
      rmean=tmpg(1:30);rscale=tmpg(31:60);rcoef=tmpg(61:90);rintercept=tmpg(91)
      end if
! v3 is trained as a causal sequence starting from exact zero hidden state.
! Do not advance an artificial zero-frame input before the first increment.
      hzero=0.d0
      write(*,*) 'ONLINE_PRED initialized mode',omode
      end subroutine

      subroutine ridge_gain_score(mx,pred,kinc,npt,score)
      real(8),intent(in)::mx,pred(6);integer,intent(in)::kinc,npt;real(8),intent(out)::score
      real(8)::f(30),norm2,l1,linf,progress,pi
      integer::i
      pi=acos(-1.d0)
      norm2=sqrt(sum(pred*pred));l1=sum(abs(pred));linf=maxval(abs(pred))
      progress=dble(kinc)/dble(max(targetinc,1))
      f(1)=mx;f(2)=log(1.d0+mx)
      do i=1,6;f(1+2*i)=pred(i);f(2+2*i)=abs(pred(i));end do
      f(15)=norm2;f(16)=l1;f(17)=linf;f(18)=log(1.d0+norm2)
      f(19)=mx*norm2;f(20)=mx/(norm2+1.d-6)
      f(21)=log(1.d0+dble(kinc));f(22)=sqrt(dble(kinc));f(23)=progress;f(24)=progress*progress
      f(25)=merge(1.d0,0.d0,progress<0.25d0)
      f(26)=merge(1.d0,0.d0,progress>=0.25d0.and.progress<0.75d0)
      f(27)=merge(1.d0,0.d0,progress>=0.75d0)
      f(28)=dble(npt)/8.d0;f(29)=sin(2.d0*pi*dble(npt)/8.d0);f(30)=cos(2.d0*pi*dble(npt)/8.d0)
      score=rintercept
      do i=1,30;score=score+rcoef(i)*(f(i)-rmean(i))/rscale(i);end do
      end subroutine

      real(8) function sigm(x)
      real(8),intent(in)::x
      if(x>=0.d0) then;sigm=1.d0/(1.d0+exp(-x));else;sigm=exp(x)/(1.d0+exp(x));end if
      end function

      subroutine tensor_from_prefix(g,outeng)
! g is sample-to-initial-crystal rotation. stress/engineering-strain helpers inline.
      real(8),intent(in)::g(3,3);real(8),intent(out)::outeng(6)
      outeng=0
      end subroutine

      subroutine online_predict_call(noel,npt,dfgrd,spred,usepred)
      use globalvariables,only: statev_sigma_t,statev_gmatinv_t,statev_gammasum_t
      integer,intent(in)::noel,npt
      real(8),intent(in)::dfgrd(3,3)
      real(8),intent(out)::spred(6)
      logical,intent(out)::usepred
      integer :: i,j,k,h,row,m,last
      real(8) ::
     +sg(6),sdv(12),G(3,3),gt(3,3),bmat(3,3),ev(3),vec(3,3),lb(3,3),henk(3,3),steng(6),lecur(6),dst(6),lev(6),dev(6)
      real(8) :: x(30),hp(nh),hn(nh),wn(192),r(nh),z(nh),nw(nh),v,hh(64),dgl(6),dm(6),pred(6),delta(6,nm),stdv(6),mxstd
      real(8) :: rawdst(6),dotv,norma,normb,cosgate
      usepred=.false.;spred=0
      if(omode==0 .or. noel>ce .or. npt>ci) return
      cur_el=noel;cur_ip=npt
      if(lastkinc(noel,npt)/=curkinc) then;lastkinc(noel,npt)=curkinc;iteracc(noel,npt)=0;end if
! Reference sequence prepends the zero state; install its GRU state lazily.
      if(.not.hinit(noel,npt)) then
      do m=1,nm;hcommit(:,noel,npt,m)=hzero(:,m);end do
      hinit(noel,npt)=.true.
      end if
      sg=statev_sigma_t(noel,npt,1:6);sdv=statev_gammasum_t(noel,npt,1:maxnslip)
      G=statev_gmatinv_t(noel,npt,:,:);gt=transpose(G)
! Previous global stress -> initial/current crystal coordinates using online gmatinv.
      bmat(1,1)=sg(1);bmat(2,2)=sg(2);bmat(3,3)=sg(3);bmat(1,2)=sg(4);bmat(2,1)=sg(4);bmat(1,3)=sg(5);
     +bmat(3,1)=sg(5);bmat(2,3)=sg(6);bmat(3,2)=sg(6);
      vec=matmul(matmul(G,bmat),gt);dev(1)=vec(1,1);dev(2)=vec(2,2);dev(3)=vec(3,3);dev(4)=vec(1,2);dev(5)=vec(1,3);dev(6)=vec(2,3)
! Symmetric Hencky strain from current DFGRD: 0.5 log(F F^T), then engineering shear.
      bmat=matmul(dfgrd,transpose(dfgrd));bmat=0.5d0*(bmat+transpose(bmat));call jacobi(bmat,3,ev,vec)
      lb=0
      do i=1,3
      do j=1,3
      do k=1,3;lb(i,j)=lb(i,j)+0.5d0*vec(i,k)*log(max(ev(k),1.d-30))*vec(j,k);end do
      end do
      end do
      steng=(/lb(1,1),lb(2,2),lb(3,3),2.d0*lb(1,2),2.d0*lb(1,3),2.d0*lb(2,3)/)
! Rotate engineering strain with tensor-safe conversion to crystal coordinates.
      bmat=0;bmat(1,1)=steng(1);bmat(2,2)=steng(2);bmat(3,3)=steng(3);bmat(1,2)=steng(4)/2;bmat(2,1)=bmat(1,2);
     +bmat(1,3)=steng(5)/2;bmat(3,1)=bmat(1,3);bmat(2,3)=steng(6)/2;bmat(3,2)=bmat(2,3);
      vec=matmul(matmul(G,bmat),gt);lecur=(/vec(1,1),vec(2,2),vec(3,3),2*vec(1,2),2*vec(1,3),2*vec(2,3)/)
! Note: DSTRAN is passed by substitute below through module cache saved by wrapper.
      dst=cached_dstran
! v3 pre-gate: cosine between actual strain-increment tensors in the global
! frame.  This cheap feature is available before running the GRU.  First
! accepted state uses cosine=1 and is rejected, matching gate training.
      rawdst=dst
      trialdst(noel,npt,:)=rawdst
      if(lastdst_valid(noel,npt)) then
      dotv=sum(rawdst(1:3)*lastdst(noel,npt,1:3))
     + +0.5d0*sum(rawdst(4:6)*lastdst(noel,npt,4:6))
      norma=sqrt(sum(rawdst(1:3)**2)
     + +0.5d0*sum(rawdst(4:6)**2))
      normb=sqrt(sum(lastdst(noel,npt,1:3)**2)
     + +0.5d0*sum(lastdst(noel,npt,4:6)**2))
      cosgate=dotv/max(norma*normb,1.d-30)
      else
      cosgate=1.d0
      end if
      bmat=0;bmat(1,1)=dst(1);bmat(2,2)=dst(2);bmat(3,3)=dst(3);bmat(1,2)=dst(4)/2;bmat(2,1)=bmat(1,2);
     +bmat(1,3)=dst(5)/2;bmat(3,1)=bmat(1,3);bmat(2,3)=dst(6)/2;bmat(3,2)=bmat(2,3);
      vec=matmul(matmul(G,bmat),gt);dst=(/vec(1,1),vec(2,2),vec(3,3),2*vec(1,2),2*vec(1,3),2*vec(2,3)/)
      x(1:6)=(dev-mps)/sps;x(7:12)=(lecur-mle)/sle;x(13:18)=(dst-mdle)/sdle;x(19:30)=(sdv-msd)/ssd
      pred=0
      do m=1,nm
      hp=hcommit(:,noel,npt,m);wn=0
      do i=1,192
      wn(i)=bih(i,m)+dot_product(wih((i-1)*30+1:i*30,m),x)
      end do
      do h=1,64
      v=wn(h)+bhh(h,m)+dot_product(whh((h-1)*64+1:h*64,m),hp);r(h)=sigm(v)
      v=wn(64+h)+bhh(64+h,m)+dot_product(whh((64+h-1)*64+1:(64+h)*64,m),hp);z(h)=sigm(v)
      v=wn(128+h)+r(h)*(bhh(128+h,m)+dot_product(whh((128+h-1)*64+1:(128+h)*64,m),hp));nw(h)=tanh(v)
      hn(h)=(1.d0-z(h))*nw(h)+z(h)*hp(h);htrial(h,noel,npt,m)=hn(h)
      end do
      dm=bhead(:,m)
      do j=1,6;dm(j)=dm(j)+dot_product(whead((j-1)*64+1:j*64,m),hn);end do
      dm=dm*sds+mds;bmat=0;bmat(1,1)=dm(1);bmat(2,2)=dm(2);bmat(3,3)=dm(3);bmat(1,2)=dm(4);bmat(2,1)=dm(4);
     +bmat(1,3)=dm(5);bmat(3,1)=dm(5);bmat(2,3)=dm(6);bmat(3,2)=dm(6);
      vec=matmul(matmul(gt,bmat),G)
      delta(:,m)=(/vec(1,1),vec(2,2),vec(3,3),
     + vec(1,2),vec(1,3),vec(2,3)/)
      pred=pred+delta(:,m)/dble(nm)
      end do
      do i=1,6
      stdv(i)=sqrt(sum((delta(i,:)-sum(delta(i,:))/dble(nm))**2)
     + /dble(nm))
      end do
! population std across nm members (biased); exact zero for nm=1.
      mxstd=maxval(stdv);spred=sg+alpha*pred
      tgain(noel,npt)=cosgate
      tvalid(noel,npt)=.true.;tstd(noel,npt)=mxstd;tpred(noel,npt,:)=pred
! Cheap gain gate learned from independent calibration counterfactuals:
! apply prediction only for strain-increment cosine <= 0.99.
      taccept(noel,npt)=(cosgate<=0.99d0)
      usepred=(omode==2 .and. taccept(noel,npt))
      end subroutine

      subroutine set_dstran(v);real(8),intent(in)::v(6);cached_dstran=v;end subroutine
      subroutine get_dstran(v);real(8),intent(out)::v(6);v=cached_dstran;end subroutine
      subroutine
     +set_call_context(kinc,v);integer,intent(in)::kinc;real(8),intent(in)::v(6);curkinc=kinc;cached_dstran=v;end
     +subroutine
      subroutine
     +online_add_iter(it);integer,intent(in)::it;if(omode==0)return;iteracc(cur_el,cur_ip)=iteracc(cur_el,cur_ip)+it;end
     +subroutine
      subroutine online_commit(kinc,kstep)
      integer,intent(in)::kinc,kstep
      integer::i,j,m,u,ios;logical::ex
      if(omode==0)return
      if(silent) then
      do i=1,ce
      do j=1,ci
      if(.not.tvalid(i,j))cycle
      do m=1,nm;hcommit(:,i,j,m)=htrial(:,i,j,m);end do
      lastdst(i,j,:)=trialdst(i,j,:)
      lastdst_valid(i,j)=.true.
      tvalid(i,j)=.false.
      end do
      end do
      return
      end if
      inquire(file=trim(logname),exist=ex);u=878
      open(u,file=trim(logname),status='unknown',position='append',action='write',iostat=ios);if(ios/=0)return
      if(.not.ex) then
      write(u,'(A)',advance='no') 'mode,kinc,kstep,noel,npt,accept,used,stdmax,'
      write(u,'(A)') 'delta1,delta2,delta3,delta4,delta5,delta6,local_iters,gain_pred'
      end if
      do i=1,ce
      do j=1,ci
      if(.not.tvalid(i,j))cycle
! Accumulate local Newton iterations for this call; reset call counter outside via subtract model not tracked per IP, CPU1 assumed.
      write(u,'(I0,",",I0,",",I0,",",I0,",",I0,",",I0,",",I0,",",ES16.8,6(",",ES16.8),",",I0,",",ES16.8)')
     +omode,kinc,kstep,i,j,merge(1,0,taccept(i,j)),
     +merge(1,0,omode==2.and.taccept(i,j)),tstd(i,j),tpred(i,j,:),
     +iteracc(i,j),tgain(i,j)
      do m=1,nm;hcommit(:,i,j,m)=htrial(:,i,j,m);end do
      lastdst(i,j,:)=trialdst(i,j,:)
      lastdst_valid(i,j)=.true.
      tvalid(i,j)=.false.
      end do
      end do
      close(u)
      end subroutine
      end module online_predict
